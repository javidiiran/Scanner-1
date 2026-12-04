
#!/usr/bin/env python3
"""Scanner 1 - Kraken Futures Technical Ratings reversal scanner.

Reports are sent only when BTC Technical Ratings on 5m, 15m, 30m and 1h
reverse completely from BUY to SELL or from SELL to BUY.

Runtime: immediate first cycle, 120-second default interval, 350-minute
default maximum runtime, no overlapping scan cycles, clean shutdown.

No trading or order execution.
"""

import json
import logging
import os
import signal
import sys
import time
import threading

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from config import (
    BTC_SYMBOL,
    XAUT_SYMBOL,
    SCAN_INTERVAL_SECONDS,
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
    get_rating_candles,
    get_ticker_map,
    get_top_directional_symbols,
    get_symbol_changes,
)

from services.smc_breakout import (
    run_smc_breakout_engine as _run_smc_breakout_engine,
)

from services.telegram import (
    send_engine_error,
    send_message,
    send_manual_status_button,
)

from services.telegram_control import run_telegram_control_loop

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

# Protect atomic state-file writes.
STATE_LOCK = threading.RLock()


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
        "ratings": {
            "last_reported_direction": None,
        },
        "smc": {
            "cooldown_until": {},
            "last_alerted_event": {},
        },
    }


def load_state() -> dict:
    """
    Load persistent Scanner 1 state.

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

        data.pop("macd", None)

        for engine in ("ratings", "smc"):
            if not isinstance(data.get(engine), dict):
                data[engine] = default[engine].copy()
            else:
                for key, value in default[engine].items():
                    if isinstance(value, dict):
                        if not isinstance(data[engine].get(key), dict):
                            data[engine][key] = {}
                    else:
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

    with STATE_LOCK:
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
# Ranking helpers
# ============================================================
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
# TECHNICAL RATINGS ENGINE
# ============================================================

def _get_btc_ratings() -> Dict[str, dict]:
    """
    Calculate BTC ratings for every configured display timeframe.
    5m, 15m, 30m and 1h are used for report confirmation.
    All other timeframes are informational/display-only.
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
    Require agreement only across configured primary trigger timeframes.

    Scanner 1 uses exactly:
    5m, 15m, 30m and 1h.

    Ratings on 4h and 1d remain visible in the report but
    cannot block or authorize a report.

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

    Send a report only after all four trigger timeframes
    completely reverse from BUY to SELL or from SELL to BUY.

    The report depends only on BTC Technical Ratings.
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

    # The first valid four-timeframe alignment establishes the baseline only.
    # A Telegram report is sent exclusively on a complete BUY <-> SELL reversal.
    if previous_direction not in ("BUY", "SELL"):
        state["ratings"]["last_reported_direction"] = direction
        save_state(state)
        logger.info(
            "Technical Ratings baseline established as %s; no report sent",
            direction,
        )
        return

    if previous_direction == direction:
        logger.info(
            "Technical Ratings: direction unchanged (%s)",
            direction,
        )
        return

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

    # Direction marker is the first visible item in the report.
    direction_marker = "🟢" if direction == "BUY" else "🔴"
    message = f"{direction_marker} {message}"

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

    # Send only the Technical Ratings reversal report.
    send_message(message)

    # Update the Technical Ratings state after its report is delivered.
    state["ratings"]["last_reported_direction"] = (
        direction
    )
    save_state(state)

    logger.info(
        "Technical Ratings report successfully delivered"
    )

    try:
        send_manual_status_button()
    except Exception:
        logger.exception(
            "Could not append the live-status button after Technical Ratings report"
        )


# ============================================================
# MANUAL STATUS REPORT - Technical Ratings only
# ============================================================

def _status_rating_text(result) -> str:
    if not result:
        return "در دسترس نیست"
    rating = str(result.get("all_rating", "UNAVAILABLE")).replace("_", " ")
    score = _safe_float(result.get("overall_score"))
    return f"{rating} ({score:+.3f})" if score is not None else rating


def send_manual_status_report() -> None:
    """Send a read-only manual snapshot of Technical Ratings only."""
    logger.info("Manual Technical Ratings status request received")
    report_sections = []
    try:
        btc_ratings = _get_btc_ratings()
        confirmed_direction = _get_btc_confirmed_direction(btc_ratings)
        five_minute = btc_ratings.get("5m") or {}

        # BTC headline: four-timeframe consensus plus BTC-only price changes.
        btc_one_hour_change = None
        btc_daily_change = None
        try:
            btc_5m_candles = get_rating_candles(BTC_SYMBOL, "5m")
            btc_one_hour_change = _get_1h_change_from_5m(btc_5m_candles)
        except Exception:
            logger.exception("Could not calculate BTC 1-hour price change")
        try:
            btc_daily_change = _get_24h_change_map().get(BTC_SYMBOL)
        except Exception:
            logger.exception("Could not retrieve BTC 24-hour price change")

        if confirmed_direction == "BUY":
            btc_headline = "🟢 BTC BUY"
        elif confirmed_direction == "SELL":
            btc_headline = "🔴 BTC SELL"
        else:
            btc_headline = "⚪ BTC NO SIGNAL (عدم هم‌جهتی چهار تایم‌فریم)"

        one_hour_text = (
            f"{btc_one_hour_change:+.2f}%"
            if btc_one_hour_change is not None else "N/A"
        )
        daily_text = (
            f"{btc_daily_change:+.2f}%"
            if btc_daily_change is not None else "N/A"
        )
        report_sections.extend([
            f"{btc_headline} | تغییر 1h: {one_hour_text} | تغییر 24h: {daily_text}",
            "📊 SCANNER 1 | وضعیت فعلی BTC TECHNICAL RATINGS",
            f"زمان بررسی: {_utc_time()}",
            "این گزارش دستی و فقط جهت اطلاع است؛ هیچ state یا شرط سیگنالی تغییر نمی‌کند.",
            "",
        ])
        five_minute_direction = get_direction(five_minute.get("all_rating"))
        ranking_direction = (
            confirmed_direction if confirmed_direction in ("BUY", "SELL")
            else five_minute_direction if five_minute_direction in ("BUY", "SELL")
            else "BUY"
        )
        ranked = get_top_directional_symbols(
            ranking_direction, count=RATINGS_REPORT_SYMBOL_COUNT + 2
        )
        ranked_symbols = [
            item["symbol"] for item in ranked
            if item.get("symbol") and item["symbol"] not in (BTC_SYMBOL, XAUT_SYMBOL)
        ][:RATINGS_REPORT_SYMBOL_COUNT]
        ticker_map = get_ticker_map()
        symbols = ([XAUT_SYMBOL] if XAUT_SYMBOL in ticker_map else []) + ranked_symbols
        btc_normalized = _normalize_rating_map(btc_ratings)
        ratings_by_symbol, price_changes = _get_symbol_ratings(symbols)
        report_sections.extend([
            "━━━━━━━━━━━━━━━━━━",
            "BTC TECHNICAL RATINGS",
            f"وضعیت هم‌جهتی تایم‌فریم‌های اصلی ({'/'.join(TRIGGER_TIMEFRAMES)}): {confirmed_direction or 'عدم هم‌جهتی / خنثی'}",
            f"جهت 5m: {five_minute_direction}",
        ])
        for timeframe in DISPLAY_TIMEFRAMES:
            report_sections.append(
                f"BTC {timeframe}: {_status_rating_text(btc_normalized.get(timeframe))}"
            )
        report_sections.extend([
            "",
            f"XAUT و نمادهای رتبه‌بندی‌شده بر مبنای {ranking_direction} "
            "(رتبه‌بندی فقط برای انتخاب نمادهاست؛ وضعیت واقعی هر نماد جداگانه نمایش داده می‌شود):",
        ])
        for symbol in symbols:
            report_sections.append(f"📌 {symbol}")
            symbol_ratings = ratings_by_symbol.get(symbol, {})
            for timeframe in DISPLAY_TIMEFRAMES:
                report_sections.append(
                    f"  {timeframe}: {_status_rating_text(symbol_ratings.get(timeframe))}"
                )
            changes = price_changes.get(symbol, {})
            one_hour = _safe_float(changes.get("1h"))
            daily = _safe_float(changes.get("24h"))
            report_sections.append(
                f"  تغییر 1h: {one_hour:+.2f}%" if one_hour is not None
                else "  تغییر 1h: در دسترس نیست"
            )
            report_sections.append(
                f"  تغییر 24h: {daily:+.2f}%" if daily is not None
                else "  تغییر 24h: در دسترس نیست"
            )
    except Exception as exc:
        logger.exception("Manual Technical Ratings status calculation failed")
        report_sections.extend([
            "━━━━━━━━━━━━━━━━━━",
            "BTC TECHNICAL RATINGS",
            f"وضعیت قابل دریافت نبود: {str(exc)[:700]}",
        ])
    send_message("\n".join(report_sections))
    try:
        send_manual_status_button()
    except Exception:
        logger.exception("Could not append the live-status button after manual report")
    logger.info("Manual Technical Ratings status report delivery completed")


# ============================================================
# Scanner execution
# ============================================================

def _run_engine_safely(
    engine_name: str,
    engine_function,
    state: dict,
) -> None:
    """
    A failed scan cycle is logged and reported without stopping
    the continuous scanner loop.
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
# SMC ORDER-BLOCK BREAKOUT ENGINE
# ============================================================

def run_smc_breakout_engine(state: dict) -> None:
    """Independent 15m SMC first-close breakout alert engine."""
    _run_smc_breakout_engine(
        state=state,
        save_state=save_state,
        state_lock=STATE_LOCK,
    )


# ============================================================
# Main scanner loop
# ============================================================

def _run_engine_loop(
    engine_name: str,
    engine_function,
    state: dict,
    deadline: float,
) -> None:
    """
    Run the Technical Ratings scanner on a fixed cadence.

    Each cycle completes before the next cycle starts, so runs never overlap.
    """
    while RUNNING and time.monotonic() < deadline:
        _run_engine_safely(
            engine_name,
            engine_function,
            state,
        )

        # Keep a full interval after this scan cycle completes.
        next_run = time.monotonic() + SCAN_INTERVAL_SECONDS

        while RUNNING and time.monotonic() < deadline:
            remaining = next_run - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 1.0))


def run_forever() -> None:
    """
    Continuous Technical Ratings scanner.

    - Technical Ratings starts immediately.
    - No overlapping scan cycles.
    - Clean shutdown at the runtime deadline.
    """
    global RUNNING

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
    logger.info(
        "Engine: BTC Technical Ratings trigger %s",
        ", ".join(TRIGGER_TIMEFRAMES),
    )
    logger.info("=" * 60)

    workers = [
        threading.Thread(
            name="telegram-manual-status-control",
            target=run_telegram_control_loop,
            args=(
                send_manual_status_report,
                lambda: RUNNING and time.monotonic() < deadline,
            ),
            daemon=True,
        ),
        threading.Thread(
            name="technical-ratings-engine",
            target=_run_engine_loop,
            args=(
                "Technical Ratings",
                run_ratings_engine,
                state,
                deadline,
            ),
            daemon=True,
        ),
        threading.Thread(
            name="smc-order-block-breakout-engine",
            target=_run_engine_loop,
            args=(
                "SMC Order-Block Breakout",
                run_smc_breakout_engine,
                state,
                deadline,
            ),
            daemon=True,
        ),
    ]

    for worker in workers:
        worker.start()

    try:
        while RUNNING and time.monotonic() < deadline:
            time.sleep(
                min(
                    1.0,
                    max(0.0, deadline - time.monotonic()),
                )
            )
    finally:
        RUNNING = False
        # Allow in-flight requests to finish and persist state, while
        # preserving the workflow's shutdown margin before its hard timeout.
        join_deadline = time.monotonic() + 480.0
        for worker in workers:
            worker.join(
                timeout=max(0.0, join_deadline - time.monotonic())
            )

    total_runtime = time.monotonic() - start_monotonic

    if total_runtime >= MAX_RUNTIME_SECONDS:
        logger.info(
            "Maximum runtime reached: %.1f minutes",
            total_runtime / 60,
        )

    still_alive = [
        worker.name for worker in workers if worker.is_alive()
    ]
    if still_alive:
        logger.warning(
            "Engine workers still stopping after join timeout: %s",
            ", ".join(still_alive),
        )

    logger.info(
        "Scanner 1 stopped after %.1f minutes",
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
