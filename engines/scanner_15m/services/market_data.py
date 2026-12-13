
"""
Scanner 1 - Kraken Futures Market Data

Responsibilities:
- Discover active perpetual futures.
- Fetch ticker data.
- Fetch OHLCV candles.
- Exclude unfinished candles.
- Rank the top 10 contracts by 24-hour percentage change.

Public market data only. No trading or order execution.
"""

import logging
import math
import time
from typing import Dict, List, Optional

import requests

from config import (
    KRAKEN_FUTURES_BASE,
    KRAKEN_CHARTS_BASE,
    BTC_SYMBOL,
    XAUT_SYMBOL,
    PERPETUAL_PREFIX,
    HTTP_TIMEOUT,
    HTTP_RETRIES,
    USER_AGENT,
)


logger = logging.getLogger(__name__)


# ============================================================
# Constants
# ============================================================

TIMEFRAME_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "12h": 43200,
    "1d": 86400,
    "1w": 604800,
}

CANDLE_TICK_TYPE = "trade"


# ============================================================
# HTTP session
# ============================================================

SESSION = requests.Session()

SESSION.headers.update({
    "Accept": "application/json",
    "User-Agent": USER_AGENT,
})


def _get_json(url: str, params=None) -> dict:
    """
    GET JSON with retry handling.
    """

    last_error = None

    for attempt in range(HTTP_RETRIES):
        try:
            response = SESSION.get(
                url,
                params=params,
                timeout=HTTP_TIMEOUT,
            )

            response.raise_for_status()

            data = response.json()

            if not isinstance(data, dict):
                raise ValueError(
                    "Kraken returned an invalid JSON object"
                )

            return data

        except (
            requests.RequestException,
            ValueError,
            TypeError,
        ) as exc:

            last_error = exc

            logger.warning(
                "Kraken request failed (%s/%s): %s",
                attempt + 1,
                HTTP_RETRIES,
                exc,
            )

            if attempt < HTTP_RETRIES - 1:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(
        f"Kraken API request failed: {last_error}"
    )


# ============================================================
# Tickers
# ============================================================

def get_all_tickers() -> List[dict]:
    """
    Get current ticker data for all Kraken Futures contracts.
    """

    url = f"{KRAKEN_FUTURES_BASE}/tickers"

    data = _get_json(url)

    if data.get("result") != "success":
        raise RuntimeError(
            f"Kraken ticker API error: {data}"
        )

    tickers = data.get("tickers")

    if not isinstance(tickers, list):
        raise RuntimeError(
            "Kraken response does not contain tickers"
        )

    return tickers


def get_ticker_map() -> Dict[str, dict]:
    """
    Return ticker data indexed by uppercase symbol.
    """

    result = {}

    for ticker in get_all_tickers():
        symbol = str(
            ticker.get("symbol", "")
        ).upper()

        if symbol:
            result[symbol] = ticker

    return result


def get_ticker(symbol: str) -> dict:
    """
    Get one symbol's ticker from the complete ticker list.
    """

    symbol = symbol.upper()

    ticker_map = get_ticker_map()

    if symbol not in ticker_map:
        raise LookupError(
            f"Ticker not found: {symbol}"
        )

    return ticker_map[symbol]


# ============================================================
# Tradable perpetual contracts
# ============================================================

def get_perpetual_symbols(
    exclude_suspended: bool = True,
) -> List[str]:
    """
    Discover currently listed perpetual futures symbols.

    Only PF_ contracts with tag='perpetual' are included.
    """

    tickers = get_all_tickers()

    symbols = []

    for ticker in tickers:
        symbol = str(
            ticker.get("symbol", "")
        ).upper()

        tag = str(
            ticker.get("tag", "")
        ).lower()

        if not symbol.startswith(PERPETUAL_PREFIX):
            continue

        if tag != "perpetual":
            continue

        if exclude_suspended and ticker.get(
            "suspended", False
        ):
            continue

        symbols.append(symbol)

    return sorted(set(symbols))


def validate_required_symbols() -> dict:
    """
    Check whether BTC and XAUT are available.
    """

    symbols = set(get_perpetual_symbols())

    return {
        "btc_available": BTC_SYMBOL in symbols,
        "xaut_available": XAUT_SYMBOL in symbols,
        "btc_symbol": BTC_SYMBOL,
        "xaut_symbol": XAUT_SYMBOL,
    }


# ============================================================
# All currently tradeable Kraken Futures contracts
# ============================================================

def get_all_tradeable_symbols() -> List[str]:
    """
    Return every tradeable, non-suspended Kraken Futures contract,
    including perpetual and dated futures, matching Scanner 10.3 scope.
    """
    data = _get_json(
        f"{KRAKEN_FUTURES_BASE}/instruments"
    )

    instruments = data.get("instruments")
    if not isinstance(instruments, list):
        raise RuntimeError(
            "Kraken instruments response does not contain instruments"
        )

    symbols = []
    for instrument in instruments:
        symbol = str(
            instrument.get("symbol", "")
        ).upper()

        if not symbol:
            continue
        if instrument.get("tradeable") is False:
            continue
        if instrument.get("suspended") is True:
            continue

        symbols.append(symbol)

    return sorted(set(symbols))


# ============================================================
# Candle data
# ============================================================

def _normalize_candle(raw: dict) -> dict:
    """
    Convert Kraken candle fields into numeric OHLCV data.
    """

    try:
        timestamp = int(raw["time"])

        # Kraken chart candle timestamps are milliseconds.
        if timestamp < 10_000_000_000:
            timestamp *= 1000

        return {
            "time": timestamp,
            "open": float(raw["open"]),
            "high": float(raw["high"]),
            "low": float(raw["low"]),
            "close": float(raw["close"]),
            "volume": float(raw["volume"]),
        }

    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:

        raise ValueError(
            f"Invalid Kraken candle: {raw}"
        ) from exc


def get_candles(
    symbol: str,
    timeframe: str,
    limit: int = 300,
    closed_only: bool = True,
) -> List[dict]:
    """
    Fetch OHLCV candles from Kraken Futures chart API.

    The currently forming candle is excluded when
    closed_only=True.

    Returned timestamps are milliseconds.
    """

    symbol = symbol.upper()

    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}"
        )

    if limit < 2:
        raise ValueError("Candle limit must be at least 2")

    interval = TIMEFRAME_SECONDS[timeframe]

    now = int(time.time())

    # Request extra candles because the latest candle
    # may still be forming.
    request_count = limit + 3

    start_time = now - (
        request_count * interval
    )

    url = (
        f"{KRAKEN_CHARTS_BASE}/"
        f"{CANDLE_TICK_TYPE}/"
        f"{symbol}/"
        f"{timeframe}"
    )

    params = {
        "from": start_time,
        "to": now,
    }

    data = _get_json(url, params=params)

    raw_candles = data.get("candles")

    if not isinstance(raw_candles, list):
        raise RuntimeError(
            f"No candles returned for {symbol} {timeframe}"
        )

    candles = [
        _normalize_candle(candle)
        for candle in raw_candles
    ]

    # Remove duplicate timestamps.
    unique = {}

    for candle in candles:
        unique[candle["time"]] = candle

    candles = sorted(
        unique.values(),
        key=lambda item: item["time"],
    )

    if closed_only:
        now_ms = int(time.time() * 1000)

        candles = [
            candle
            for candle in candles
            if (
                candle["time"]
                + interval * 1000
                <= now_ms
            )
        ]

    candles = candles[-limit:]

    if len(candles) < 2:
        raise RuntimeError(
            f"Insufficient closed candles for "
            f"{symbol} {timeframe}: {len(candles)}"
        )

    return candles


def get_rating_candles(
    symbol: str,
    timeframe: str,
) -> List[dict]:
    """
    Fetch enough closed candles for Technical Ratings.
    """

    return get_candles(
        symbol=symbol,
        timeframe=timeframe,
        limit=300,
        closed_only=True,
    )


# ============================================================
# Daily percentage change
# ============================================================

def get_24h_change(ticker: dict) -> float:
    """
    Return Kraken's 24-hour percentage change.
    """

    value = ticker.get("change24h")

    if value is None:
        raise ValueError(
            "Ticker is missing change24h"
        )

    change = float(value)

    if not math.isfinite(change):
        raise ValueError(
            "Invalid change24h value"
        )

    return change


def get_symbol_changes() -> List[dict]:
    """
    Return 24-hour percentage change for active perpetuals.
    """

    tickers = get_all_tickers()

    result = []

    for ticker in tickers:
        symbol = str(
            ticker.get("symbol", "")
        ).upper()

        if not symbol.startswith(PERPETUAL_PREFIX):
            continue

        if str(
            ticker.get("tag", "")
        ).lower() != "perpetual":
            continue

        if ticker.get("suspended", False):
            continue

        try:
            change = get_24h_change(ticker)

        except (ValueError, TypeError):
            logger.warning(
                "Skipping ticker with invalid change: %s",
                symbol,
            )
            continue

        result.append({
            "symbol": symbol,
            "change24h": change,
            "last": ticker.get("last"),
            "volume24h": ticker.get("volumeQuote"),
        })

    return result


# ============================================================
# Top 10 directional ranking
# ============================================================

def get_top_directional_symbols(
    direction: str,
    count: int = 10,
) -> List[dict]:
    """
    BUY:
        Highest positive/least negative 24h changes.

    SELL:
        Lowest 24h changes.

    XAUT is excluded because it is reported separately.
    """

    direction = direction.upper()

    if direction not in ("BUY", "SELL"):
        raise ValueError(
            "Direction must be BUY or SELL"
        )

    if count < 1:
        raise ValueError(
            "Count must be positive"
        )

    symbols = get_symbol_changes()

    # XAUT is always reported separately.
    symbols = [
        item for item in symbols
        if item["symbol"] != XAUT_SYMBOL
    ]

    if direction == "BUY":
        symbols.sort(
            key=lambda item: item["change24h"],
            reverse=True,
        )

    else:
        symbols.sort(
            key=lambda item: item["change24h"]
        )

    selected = symbols[:count]

    if len(selected) < count:
        logger.warning(
            "Only %s symbols available for %s ranking",
            len(selected),
            direction,
        )

    return selected


def get_top_gainers(count: int = 10) -> List[dict]:
    return get_top_directional_symbols(
        "BUY",
        count,
    )


def get_top_losers(count: int = 10) -> List[dict]:
    return get_top_directional_symbols(
        "SELL",
        count,
    )


# ============================================================
# Convenience functions
# ============================================================

def get_report_symbols(direction: str) -> List[str]:
    """
    Return XAUT plus the top 10 directional symbols.

    XAUT is kept separate and is not counted among the 10.
    """

    ranked = get_top_directional_symbols(
        direction,
        count=10,
    )

    symbols = [XAUT_SYMBOL]

    symbols.extend(
        item["symbol"]
        for item in ranked
    )

    return symbols


def get_market_snapshot() -> dict:
    """
    Return a compact market snapshot.
    """

    ticker_map = get_ticker_map()

    btc = ticker_map.get(BTC_SYMBOL)
    xaut = ticker_map.get(XAUT_SYMBOL)

    return {
        "btc": btc,
        "xaut": xaut,
        "perpetual_count": len(
            get_perpetual_symbols()
        ),
        "xaut_available": xaut is not None,
    }
