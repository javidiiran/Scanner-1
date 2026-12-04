
#!/usr/bin/env python3
"""
Scanner 1 - Kraken Futures

Independent engines:

1. BTC 30m Impulse MACD crossover:
   - Official LazyBear Impulse MACD.
   - lengthMA=34, lengthSignal=9.
   - Closed candles only.
   - BUY/SELL on confirmed Impulse MACD crossover.
   - Neutral MD values are ignored.
   - Report: BTC + XAUT + 10 directional daily movers.
   - 12 Impulse MACD charts.

2. BTC Technical Ratings:
   - Trigger: 5m + 15m + 30m + 1h.
   - All four must agree on BUY or SELL.
   - First aligned direction generates a report.
   - Further reports require a complete reversal.
   - Report includes six timeframes for BTC, XAUT and
     the ten directional daily movers.
   - Also attaches BTC 30m Impulse MACD chart with 50 candles.

Runtime:
   - First cycle starts immediately.
   - Scan interval: 120 seconds by default.
   - Maximum runtime: 350 minutes by default.
   - Clean shutdown after the runtime limit.
   - No overlapping cycles.

No trading or order execution.
"""

import json
import logging
import os
import signal
import sys
import time
import tempfile

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from config import (
    BTC_SYMBOL,
    XAUT_SYMBOL,
    SCAN_INTERVAL_SECONDS,
    MACD_REPORT_SYMBOL_COUNT,
    RATINGS_TRIGGER_TIMEFRAMES,
    RATINGS_DISPLAY_TIMEFRAMES,
    RATINGS_REPORT_SYMBOL_COUNT,
    STATE_FILE,
)

from indicators.technical_ratings import (
    calculate_technical_ratings,
    get_direction,
)

from services.market_data import (
    get_candles,
    get_rating_candles,
    get_macd_candles,
    get_ticker_map,
    get_top_directional_symbols,
    get_symbol_changes,
)

from services.telegram import (
    send_signal_report,
    send_engine_error,
)

from reports.ratings_report import build_ratings_report


# ============================================================
# Logging
# ============================================================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("scanner1")


# ============================================================
# Runtime configuration
# ============================================================

RUNNING = True

MAX_RUNTIME_SECONDS = int(
    os.getenv(
        "MAX_RUNTIME_SECONDS",
        str(350 * 60),
    )
)

DISPLAY_TIMEFRAMES = tuple(
    RATINGS_DISPLAY_TIMEFRAMES
)

TRIGGER_TIMEFRAMES = tuple(
    RATINGS_TRIGGER_TIMEFRAMES
)


def _handle_shutdown(signum, frame):
    global RUNNING

    logger.info(
        "Shutdown signal received: %s",
        signum,
    )

    RUNNING = False


signal.signal(signal.SIGINT, _handle_shutdown)
signal.signal(signal.SIGTERM, _handle_shutdown)


# ============================================================
# Persistent state
# ============================================================

def _default_state() -> dict:
    return {
        "version": 1,
        "macd": {
            "last_reported_candle": None,
            "last_reported_direction": None,
        },
        "ratings": {
            "last_reported_direction": None,
        },
    }


def load_state() -> dict:
    """
    Load persistent engine state.

    Invalid or missing state starts with defaults.
    """

    if not os.path.isfile(STATE_FILE):
        return _default_state()

    try:
        with open(
            STATE_FILE,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("State must be a JSON object")

        default = _default_state()

        for engine in ("macd", "ratings"):
            if not isinstance(data.get(engine), dict):
                data[engine] = default[engine].copy()
            else:
                for key, value in default[engine].items():
                    data[engine].setdefault(key, value)

        data.setdefault("version", 1)

        return data

    except Exception:
        logger.exception(
            "Could not load state file; using defaults"
        )

        return _default_state()


def save_state(state: dict) -> None:
    """
    Atomically save state to disk.
    """

    directory = os.path.dirname(
        os.path.abspath(STATE_FILE)
    )

    os.makedirs(
        directory,
        exist_ok=True,
    )

    temporary_path = STATE_FILE + ".tmp"

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            state,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.flush()
        os.fsync(file.fileno())

    os.replace(
        temporary_path,
        STATE_FILE,
    )


# ============================================================
# General helpers
# ============================================================

def _utc_time() -> str:
    return datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_float(value) -> Optional[float]:
    try:
        result = float(value)

        if result != result:
            return None

        if result in (float("inf"), float("-inf")):
            return None

        return result

    except (TypeError, ValueError):
        return None


def _rating_with_alias(result: Optional[dict]):
    """
    ratings_report.py expects the key 'rating'.

    technical_ratings.py returns 'all_rating'.

    Add an in-memory alias without changing either file.
    """

    if not result:
        return None

    normalized = dict(result)

    normalized["rating"] = result.get(
        "all_rating",
        "UNAVAILABLE",
    )

    return normalized


def _normalize_rating_map(
    ratings: Dict[str, dict],
) -> Dict[str, dict]:

    return {
        timeframe: _rating_with_alias(result)
        for timeframe, result in ratings.items()
    }


def _fetch_ratings(
    symbol: str,
    timeframe: str,
) -> dict:
    """
    Calculate Technical Ratings from closed candles.
    """

    candles = get_rating_candles(
        symbol,
        timeframe,
    )

    return calculate_technical_ratings(candles)


def _get_1h_change_from_5m(
    candles: List[dict],
) -> Optional[float]:
    """
    Estimate one-hour change using closed 5m candles.

    Compares the latest closed candle with the close
    twelve 5m candles earlier.
    """

    if len(candles) < 13:
        return None

    previous = _safe_float(
        candles[-13].get("close")
    )

    current = _safe_float(
        candles[-1].get("close")
    )

    if previous is None or current is None or previous == 0:
        return None

    return (
        (current - previous)
        / previous
    ) * 100.0


def _get_24h_change_map() -> Dict[str, float]:
    """
    Fetch 24-hour percentage changes once.
    """

    result = {}

    for item in get_symbol_changes():
        symbol = item.get("symbol")

        change = _safe_float(
            item.get("change24h")
        )

        if symbol and change is not None:
            result[symbol] = change

    return result


# ============================================================
# Impulse MACD chart calculation and rendering
# ============================================================

def _sma_with_none(
    values: List[Optional[float]],
    length: int,
) -> List[Optional[float]]:
    """
    Simple moving average.

    A value is produced only when the complete window
    contains valid values.
    """

    output = [None] * len(values)

    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]

        if any(value is None for value in window):
            continue

        output[i] = sum(window) / length

    return output


def _smma(
    values: List[float],
    length: int,
) -> List[Optional[float]]:
    """
    LazyBear-style SMMA.

    Initial value is SMA(length), followed by:
    SMMA = (previous SMMA * (length - 1) + source) / length
    """

    output = [None] * len(values)

    if len(values) < length:
        return output

    initial = sum(values[:length]) / length
    output[length - 1] = initial

    for i in range(length, len(values)):
        previous = output[i - 1]

        output[i] = (
            previous * (length - 1) + values[i]
        ) / length

    return output


def _ema_with_none(
    values: List[Optional[float]],
    length: int,
) -> List[Optional[float]]:
    """
    EMA that starts at the first valid source value.

    Used for the ZLEMA calculation in Impulse MACD.
    """

    output = [None] * len(values)

    alpha = 2.0 / (length + 1.0)

    previous = None

    for i, value in enumerate(values):
        if value is None:
            continue

        if previous is None:
            previous = value
        else:
            previous = (
                alpha * value
                + (1.0 - alpha) * previous
            )

        output[i] = previous

    return output


def _calculate_impulse_macd(
    candles: List[dict],
    length_ma: int = 34,
    length_signal: int = 9,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """
    Calculate LazyBear Impulse MACD.

    src = (high + low + close) / 3
    hi  = SMMA(high, lengthMA)
    lo  = SMMA(low, lengthMA)
    mi  = ZLEMA(src, lengthMA)

    md = mi > hi ? mi - hi :
         mi < lo ? mi - lo : 0

    signal = SMA(md, lengthSignal)

    Only MD and Signal are returned for charting.
    """

    if len(candles) < length_ma + length_signal:
        raise ValueError(
            "Not enough candles for Impulse MACD chart: "
            f"received {len(candles)}, "
            f"need at least {length_ma + length_signal}"
        )

    highs = []
    lows = []
    sources = []

    for candle in candles:
        high = _safe_float(candle.get("high"))
        low = _safe_float(candle.get("low"))
        close = _safe_float(candle.get("close"))

        if high is None or low is None or close is None:
            raise ValueError(
                "Invalid OHLC value in Impulse MACD chart data"
            )

        highs.append(high)
        lows.append(low)

        sources.append(
            (high + low + close) / 3.0
        )

    hi = _smma(
        highs,
        length_ma,
    )

    lo = _smma(
        lows,
        length_ma,
    )

    lag = (length_ma - 1) // 2

    zlema_source = [None] * len(sources)

    for i in range(lag, len(sources)):
        zlema_source[i] = (
            sources[i]
            + (sources[i] - sources[i - lag])
        )

    mi = _ema_with_none(
        zlema_source,
        length_ma,
    )

    md = [None] * len(candles)

    for i in range(len(candles)):
        if (
            mi[i] is None
            or hi[i] is None
            or lo[i] is None
        ):
            continue

        if mi[i] > hi[i]:
            md[i] = mi[i] - hi[i]

        elif mi[i] < lo[i]:
            md[i] = mi[i] - lo[i]

        else:
            md[i] = 0.0

    signal_line = _sma_with_none(
        md,
        length_signal,
    )

    return md, signal_line


def detect_impulse_macd_crossover(
    candles: List[dict],
    candle_timestamps: List[int],
    length_ma: int = 34,
    length_signal: int = 9,
):
    """
    Detect a NEW Impulse MACD crossover using
    the exact same calculation as the chart.

    BUY:
        Previous MD < Previous Signal
        Current MD > Current Signal

    SELL:
        Previous MD > Previous Signal
        Current MD < Current Signal

    Neutral MD == 0 is ignored.

    Uses the latest two CLOSED candles.
    No next-candle confirmation is required.
    """

    if len(candles) != len(candle_timestamps):
        raise ValueError(
            "Candles and timestamps must have equal lengths"
        )

    if len(candles) < length_ma + length_signal:
        return None

    md, signal_line = _calculate_impulse_macd(
        candles,
        length_ma=length_ma,
        length_signal=length_signal,
    )

    previous_md = md[-2]
    current_md = md[-1]

    previous_signal = signal_line[-2]
    current_signal = signal_line[-1]

    if any(
        value is None
        for value in (
            previous_md,
            current_md,
            previous_signal,
            current_signal,
        )
    ):
        return None

    # Ignore neutral Impulse states.
    if previous_md == 0.0 or current_md == 0.0:
        return None

    previous_difference = (
        previous_md - previous_signal
    )

    current_difference = (
        current_md - current_signal
    )

    direction = None

    if (
        previous_difference < 0.0
        and current_difference > 0.0
    ):
        direction = "BUY"

    elif (
        previous_difference > 0.0
        and current_difference < 0.0
    ):
        direction = "SELL"

    if direction is None:
        return None

    return SimpleNamespace(
        direction=direction,
        macd=float(current_md),
        signal=float(current_signal),
        histogram=float(current_difference),
        previous_macd=float(previous_md),
        previous_signal=float(previous_signal),
        previous_histogram=float(previous_difference),
        candle_timestamp=int(candle_timestamps[-1]),
    )


def _create_impulse_macd_chart(
    symbol: str,
    candles: List[dict],
    direction: str,
    limit: int = 100,
) -> str:
    """
    Create an Impulse MACD chart.

    Chart contains only:
      - Impulse MACD (MD)
      - Impulse MACD Signal

    Only genuine non-neutral line crossings are marked.

    No histogram is plotted.
    """

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    chart_candles = candles[-limit:]

    if len(chart_candles) < 34 + 9:
        raise ValueError(
            f"{symbol}: insufficient closed candles "
            "for Impulse MACD chart"
        )

    md, signal_line = _calculate_impulse_macd(
        chart_candles,
        length_ma=34,
        length_signal=9,
    )

    valid_md_x = []
    valid_md = []

    valid_signal_x = []
    valid_signal = []

    for i in range(len(chart_candles)):
        if md[i] is not None:
            valid_md_x.append(i)
            valid_md.append(md[i])

        if signal_line[i] is not None:
            valid_signal_x.append(i)
            valid_signal.append(signal_line[i])

    if not valid_md or not valid_signal:
        raise ValueError(
            f"{symbol}: Impulse MACD values unavailable"
        )

    fig, ax = plt.subplots(
        figsize=(12, 5),
        dpi=130,
    )

    try:
        ax.plot(
            valid_md_x,
            valid_md,
            label="Impulse MACD (MD)",
            linewidth=1.8,
        )

        ax.plot(
            valid_signal_x,
            valid_signal,
            label="Impulse MACD Signal",
            linewidth=1.6,
        )

        # Mark only valid non-neutral crossings.
        for i in range(1, len(chart_candles)):
            if (
                md[i - 1] is None
                or md[i] is None
                or signal_line[i - 1] is None
                or signal_line[i] is None
            ):
                continue

            previous_difference = (
                md[i - 1] - signal_line[i - 1]
            )

            current_difference = (
                md[i] - signal_line[i]
            )

            # BUY: genuine upward crossover.
            # Both MD values must be non-zero.
            if (
                md[i - 1] != 0.0
                and md[i] != 0.0
                and previous_difference < 0.0
                and current_difference > 0.0
            ):
                ax.scatter(
                    i,
                    md[i],
                    marker="^",
                    s=85,
                    color="green",
                    zorder=5,
                )

                ax.annotate(
                    "BUY",
                    (i, md[i]),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="green",
                    fontweight="bold",
                )

            # SELL: genuine downward crossover.
            # Both MD values must be non-zero.
            elif (
                md[i - 1] != 0.0
                and md[i] != 0.0
                and previous_difference > 0.0
                and current_difference < 0.0
            ):
                ax.scatter(
                    i,
                    md[i],
                    marker="v",
                    s=85,
                    color="red",
                    zorder=5,
                )

                ax.annotate(
                    "SELL",
                    (i, md[i]),
                    xytext=(0, -15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="red",
                    fontweight="bold",
                )

        ax.axhline(
            0,
            linewidth=0.8,
            alpha=0.6,
        )

        ax.set_title(
            f"{symbol} | Impulse MACD | 30m | "
            f"Direction: {direction}"
        )

        ax.set_xlabel(
            "Closed candle index"
        )

        ax.set_ylabel(
            "Impulse MACD value"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend(
            loc="best",
        )

        fig.tight_layout()

        file_descriptor, chart_path = tempfile.mkstemp(
            prefix="scanner1_impulse_macd_",
            suffix=".png",
        )

        os.close(file_descriptor)

        fig.savefig(
            chart_path,
            format="png",
            bbox_inches="tight",
        )

        return chart_path

    finally:
        plt.close(fig)


def _create_impulse_macd_report_charts(
    symbols: List[str],
    candles_by_symbol: Dict[str, List[dict]],
    direction: str,
) -> List[dict]:
    """
    Create one Impulse MACD chart for every report symbol.

    Expected symbols:
      BTC + XAUT + 10 directional daily movers.
    """

    image_items = []

    try:
        for symbol in symbols:
            candles = candles_by_symbol.get(symbol)

            if not candles:
                raise RuntimeError(
                    f"No chart candles available for {symbol}"
                )

            chart_path = _create_impulse_macd_chart(
                symbol=symbol,
                candles=candles,
                direction=direction,
                limit=100,
            )

            image_items.append({
                "symbol": symbol,
                "path": chart_path,
                "caption": (
                    f"{'🟢' if direction == 'BUY' else '🔴'} "
                    f"{direction} | {symbol} | "
                    "Impulse MACD 30m"
                ),
            })

        return image_items

    except Exception:
        # Remove already-created temporary charts if
        # a later symbol fails.
        for item in image_items:
            path = item.get("path")

            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning(
                        "Could not remove temporary chart: %s",
                        path,
                    )

        raise


# ============================================================
# Ranking helpers
# ============================================================

def _get_ranked_symbols(
    direction: str,
    count: int,
) -> List[str]:
    """
    Return exactly the requested number of ranked symbols.

    XAUT is excluded by market_data.py because it is
    reported separately.
    """

    ranked = get_top_directional_symbols(
        direction,
        count=count,
    )

    symbols = [
        item["symbol"]
        for item in ranked
        if item.get("symbol")
        and item.get("symbol") != XAUT_SYMBOL
    ]

    symbols = list(dict.fromkeys(symbols))

    if len(symbols) != count:
        raise RuntimeError(
            f"Need {count} ranked symbols, "
            f"but only {len(symbols)} are available"
        )

    return symbols


# ============================================================
# ENGINE 1 - IMPULSE MACD
# ============================================================

def run_macd_engine(state: dict) -> None:
    """
    Independent BTC 30m Impulse MACD crossover engine.

    Uses the official LazyBear Impulse MACD parameters:
    lengthMA=34, lengthSignal=9.

    The indicator function receives closed OHLC candles.
    """

    logger.info(
        "Impulse MACD engine: checking BTC 30m"
    )

    candles = get_macd_candles(
        BTC_SYMBOL
    )

    timestamps = [
        candle["time"]
        for candle in candles
    ]

    result = detect_impulse_macd_crossover(
        candles=candles,
        candle_timestamps=timestamps,
        length_ma=34,
        length_signal=9,
    )

    if result is None:
        logger.info(
            "Impulse MACD engine: no new confirmed crossover"
        )
        return

    direction = result.direction

    last_reported = state["macd"].get(
        "last_reported_candle"
    )

    if (
        last_reported is not None
        and result.candle_timestamp <= int(last_reported)
    ):
        logger.info(
            "Impulse MACD engine: crossover candle already processed"
        )
        return

    logger.info(
        "Impulse MACD crossover detected: %s | candle=%s",
        direction,
        result.candle_timestamp,
    )

    ranked_symbols = _get_ranked_symbols(
        direction,
        MACD_REPORT_SYMBOL_COUNT,
    )

    symbols = [
        BTC_SYMBOL,
        XAUT_SYMBOL,
        *ranked_symbols,
    ]

    if len(symbols) != 12:
        raise RuntimeError(
            "MACD report must contain exactly 12 symbols"
        )

    if len(set(symbols)) != 12:
        raise RuntimeError(
            "MACD report contains duplicate symbols"
        )

    ticker_map = get_ticker_map()

    if XAUT_SYMBOL not in ticker_map:
        raise RuntimeError(
            "XAUT ticker unavailable; MACD report not sent"
        )

    candles_by_symbol = {}

    for symbol in symbols:
        logger.info(
            "Impulse MACD chart data: %s",
            symbol,
        )

        candles_by_symbol[symbol] = get_candles(
            symbol=symbol,
            timeframe="30m",
            limit=100,
            closed_only=True,
        )

    image_items = []

    try:
        image_items = _create_impulse_macd_report_charts(
            symbols=symbols,
            candles_by_symbol=candles_by_symbol,
            direction=direction,
        )

        message = (
            f"{'🟢' if direction == 'BUY' else '🔴'} "
            f"SCANNER 1 | BTC IMPULSE MACD 30m\n\n"
            f"BTC: {BTC_SYMBOL}\n"
            f"Direction: {direction}\n"
            f"Confirmed closed candle: "
            f"{result.candle_timestamp}\n\n"
            f"Impulse MACD (MD): {result.macd:.8f}\n"
            f"Signal: {result.signal:.8f}\n"
            f"Histogram: {result.histogram:.8f}\n\n"
            f"Previous MD: {result.previous_macd:.8f}\n"
            f"Previous Signal: {result.previous_signal:.8f}\n\n"
            f"Report time: {_utc_time()}\n\n"
            f"Images: BTC + XAUT + 10 ranked symbols\n"
            f"Ranking: 24-hour percentage change\n"
            f"Source: Kraken Futures"
        )

        send_signal_report(
            direction=direction,
            message=message,
            images=image_items,
        )

        state["macd"]["last_reported_candle"] = (
            result.candle_timestamp
        )

        state["macd"]["last_reported_direction"] = (
            direction
        )

        save_state(state)

        logger.info(
            "Impulse MACD report successfully delivered"
        )

    finally:
        for item in image_items:
            path = item.get("path")

            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning(
                        "Could not remove temporary chart: %s",
                        path,
                    )


# ============================================================
# ENGINE 2 - TECHNICAL RATINGS
# ============================================================

def _get_btc_ratings() -> Dict[str, dict]:
    """
    Calculate BTC ratings for all six display timeframes.
    """

    results = {}

    for timeframe in DISPLAY_TIMEFRAMES:
        logger.info("BTC Technical Ratings: %s (internal calculation)", timeframe)
        try:
            result = _fetch_ratings(BTC_SYMBOL, timeframe)
            results[timeframe] = result
            logger.info(
                "BTC Technical Ratings %s | MA=%+.3f (%s) | OSC=%+.3f (%s) | ALL=%+.3f (%s)",
                timeframe,
                result["ma_score"], result["ma_rating"],
                result["oscillator_score"], result["oscillator_rating"],
                result["overall_score"], result["all_rating"],
            )
        except Exception as exc:
            # A report-only timeframe failure must not stop the independent
            # BTC trigger timeframes from being calculated and reported.
            logger.exception(
                "BTC Technical Ratings calculation failed for %s; continuing other timeframes: %s",
                timeframe, exc,
            )
            results[timeframe] = None

    return results


def _get_btc_confirmed_direction(
    btc_ratings: Dict[str, dict],
) -> Optional[str]:
    """
    Require all configured trigger timeframes to agree.

    Scanner 1 configuration will use:
    5m, 15m, 30m and 1h.

    STRONG_BUY and BUY are treated as BUY.
    STRONG_SELL and SELL are treated as SELL.
    NEUTRAL is never accepted.
    """

    directions = []

    for timeframe in TRIGGER_TIMEFRAMES:
        result = btc_ratings.get(timeframe)

        if not result:
            logger.warning(
                "BTC Technical Ratings trigger unavailable for %s; cannot confirm direction",
                timeframe,
            )
            return None

        rating = result.get("all_rating")

        direction = get_direction(rating)

        if direction == "NEUTRAL":
            return None

        directions.append(direction)

    if len(set(directions)) != 1:
        return None

    direction = directions[0]

    if direction not in ("BUY", "SELL"):
        return None

    return direction


def _get_symbol_ratings(
    symbols: List[str],
) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """
    Fetch six timeframe ratings and price changes
    for XAUT and the ten ranked symbols.

    Individual symbol/timeframe failures are logged.
    Other symbols continue to be processed.
    """

    ratings_by_symbol = {}
    price_changes = {}

    for symbol in symbols:
        logger.info(
            "Technical Ratings report data: %s",
            symbol,
        )

        symbol_ratings = {}

        one_hour_change = None

        five_minute_candles = None

        try:
            five_minute_candles = get_rating_candles(
                symbol,
                "5m",
            )

            symbol_ratings["5m"] = (
                calculate_technical_ratings(
                    five_minute_candles
                )
            )

            one_hour_change = _get_1h_change_from_5m(
                five_minute_candles
            )

        except Exception:
            logger.exception(
                "Could not calculate %s 5m rating",
                symbol,
            )

        for timeframe in DISPLAY_TIMEFRAMES:
            if timeframe == "5m":
                continue

            try:
                symbol_ratings[timeframe] = _fetch_ratings(
                    symbol,
                    timeframe,
                )

            except Exception:
                logger.exception(
                    "Could not calculate %s %s rating",
                    symbol,
                    timeframe,
                )

        ratings_by_symbol[symbol] = (
            _normalize_rating_map(symbol_ratings)
        )

        price_changes[symbol] = {
            "1h": one_hour_change,
            "24h": None,
        }

    try:
        changes = _get_24h_change_map()

        for symbol in symbols:
            price_changes[symbol]["24h"] = (
                changes.get(symbol)
            )

    except Exception:
        logger.exception(
            "Could not retrieve 24-hour price changes"
        )

    return ratings_by_symbol, price_changes


def run_ratings_engine(state: dict) -> None:
    """
    Independent BTC Technical Ratings engine.

    On every valid initial alignment or complete reversal,
    send the normal ratings report together with one BTC
    30m Impulse MACD chart containing the latest 50
    closed candles.

    This attachment does not change the independent
    Impulse MACD crossover engine or its reporting conditions.
    """

    logger.info(
        "Technical Ratings engine: checking BTC"
    )

    btc_ratings = _get_btc_ratings()

    direction = _get_btc_confirmed_direction(
        btc_ratings
    )

    if direction is None:
        logger.info(
            "Technical Ratings: BTC trigger timeframes "
            "are not aligned"
        )
        return

    previous_direction = state["ratings"].get(
        "last_reported_direction"
    )

    if previous_direction == direction:
        logger.info(
            "Technical Ratings: direction unchanged (%s)",
            direction,
        )
        return

    if previous_direction not in (None, "BUY", "SELL"):
        logger.warning(
            "Unknown previous ratings direction: %s",
            previous_direction,
        )

    logger.info(
        "Technical Ratings confirmed: %s",
        direction,
    )

    ranked_symbols = _get_ranked_symbols(
        direction,
        RATINGS_REPORT_SYMBOL_COUNT,
    )

    symbols = [
        XAUT_SYMBOL,
        *ranked_symbols,
    ]

    ticker_map = get_ticker_map()

    xaut_available = (
        XAUT_SYMBOL in ticker_map
    )

    if not xaut_available:
        logger.warning(
            "XAUT is unavailable; report will mark it unavailable"
        )

    # BTC already has all display timeframe ratings.
    btc_ratings_for_report = _normalize_rating_map(
        btc_ratings
    )

    ratings_by_symbol, price_changes = (
        _get_symbol_ratings(symbols)
    )

    message = build_ratings_report(
        direction=direction,
        btc_ratings=btc_ratings_for_report,
        symbols=symbols,
        ratings_by_symbol=ratings_by_symbol,
        price_changes=price_changes,
        xaut_available=xaut_available,
    )

    # Include the trigger state explicitly.
    trigger_summary = "\n".join(
        f"{tf}: {btc_ratings[tf]['all_rating']}"
        for tf in TRIGGER_TIMEFRAMES
    )

    message = (
        message
        + "\n\nتأیید جهت بیت‌کوین:\n"
        + trigger_summary
        + f"\n\nزمان گزارش: {_utc_time()}"
    )

    # --------------------------------------------------------
    # BTC 30m Impulse MACD chart attachment
    # --------------------------------------------------------

    image_items = []

    try:
        # Fetch BTC 30m candles.
        # The market-data function supplies closed candles.
        btc_macd_candles = get_macd_candles(
            BTC_SYMBOL
        )

        # Create Impulse MACD chart with latest 50 candles.
        btc_macd_chart_path = _create_impulse_macd_chart(
            symbol=BTC_SYMBOL,
            candles=btc_macd_candles,
            direction=direction,
            limit=50,
        )

        image_items.append({
            "symbol": BTC_SYMBOL,
            "path": btc_macd_chart_path,
            "caption": (
                f"{'🟢' if direction == 'BUY' else '🔴'} "
                f"{direction} | BTC | "
                "Impulse MACD 30m | 50 closed candles"
            ),
        })

        # Send report text first, followed by the BTC chart.
        send_signal_report(
            direction=direction,
            message=message,
            images=image_items,
        )

        # Update state only after successful delivery.
        state["ratings"]["last_reported_direction"] = (
            direction
        )

        save_state(state)

        logger.info(
            "Technical Ratings report with BTC "
            "Impulse MACD chart successfully delivered"
        )

    finally:
        # Delete temporary chart after sending or failure.
        for item in image_items:
            path = item.get("path")

            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning(
                        "Could not remove temporary BTC "
                        "Impulse MACD chart: %s",
                        path,
                    )


# ============================================================
# Independent engine execution
# ============================================================

def _run_engine_safely(
    engine_name: str,
    engine_function,
    state: dict,
) -> None:
    """
    An engine failure must never prevent the other engine
    from running in the same scan cycle.
    """

    try:
        engine_function(state)

    except Exception as exc:
        logger.exception(
            "%s engine failed",
            engine_name,
        )

        try:
            send_engine_error(
                engine_name,
                exc,
            )
        except Exception:
            logger.exception(
                "Could not send %s error notification",
                engine_name,
            )


# ============================================================
# Main scanner loop
# ============================================================

def run_forever() -> None:
    """
    Continuous scanner loop.

    - First cycle starts immediately.
    - Next cycle starts after the configured interval.
    - No overlapping cycles.
    - Each engine is isolated from the other.
    - Stops cleanly after MAX_RUNTIME_SECONDS.
    """

    if SCAN_INTERVAL_SECONDS < 10:
        raise ValueError(
            "SCAN_INTERVAL_SECONDS must be at least 10"
        )

    if MAX_RUNTIME_SECONDS <= 0:
        raise ValueError(
            "MAX_RUNTIME_SECONDS must be greater than zero"
        )

    state = load_state()

    start_monotonic = time.monotonic()
    deadline = start_monotonic + MAX_RUNTIME_SECONDS

    logger.info("=" * 60)
    logger.info("Scanner 1 started")
    logger.info("BTC symbol: %s", BTC_SYMBOL)
    logger.info("XAUT symbol: %s", XAUT_SYMBOL)

    logger.info(
        "Scan interval: %s seconds",
        SCAN_INTERVAL_SECONDS,
    )

    logger.info(
        "Maximum runtime: %s seconds (%.1f minutes)",
        MAX_RUNTIME_SECONDS,
        MAX_RUNTIME_SECONDS / 60,
    )

    logger.info("MACD engine: BTC 30m Impulse MACD")

    logger.info(
        "Technical Ratings trigger: %s",
        ", ".join(TRIGGER_TIMEFRAMES),
    )

    logger.info("=" * 60)

    while RUNNING and time.monotonic() < deadline:
        cycle_start = time.monotonic()

        logger.info(
            "Starting new scan cycle"
        )

        # Engine 1: Impulse MACD
        _run_engine_safely(
            "Impulse MACD 30m",
            run_macd_engine,
            state,
        )

        # Do not start another engine after the deadline
        # or after receiving a shutdown signal.
        if (
            RUNNING
            and time.monotonic() < deadline
        ):
            _run_engine_safely(
                "Technical Ratings",
                run_ratings_engine,
                state,
            )

        elapsed = time.monotonic() - cycle_start

        remaining_scan = max(
            0.0,
            SCAN_INTERVAL_SECONDS - elapsed,
        )

        remaining_runtime = max(
            0.0,
            deadline - time.monotonic(),
        )

        sleep_duration = min(
            remaining_scan,
            remaining_runtime,
        )

        logger.info(
            "Cycle completed in %.1f seconds; "
            "next cycle in %.1f seconds",
            elapsed,
            sleep_duration,
        )

        # Interruptible sleep.
        while RUNNING and sleep_duration > 0:
            step = min(sleep_duration, 1.0)

            time.sleep(step)

            sleep_duration -= step

    total_runtime = (
        time.monotonic() - start_monotonic
    )

    if total_runtime >= MAX_RUNTIME_SECONDS:
        logger.info(
            "Maximum runtime reached: %.1f minutes",
            total_runtime / 60,
        )

    logger.info(
        "Scanner 1 stopped cleanly after %.1f minutes",
        total_runtime / 60,
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    try:
        run_forever()

    except KeyboardInterrupt:
        logger.info(
            "Scanner interrupted by keyboard"
        )

    except Exception:
        logger.exception(
            "Fatal Scanner 1 error"
        )
        sys.exit(1)
