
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
import tempfile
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
    calculate_rsi,
    calculate_technical_ratings,
    get_direction,
)

from indicators.macd import (
    calculate_impulse_macd as _calculate_impulse_macd_core,
    get_impulse_macd_valid_positions,
)

from services.market_data import (
    get_candles,
    get_rating_candles,
    get_ticker_map,
    get_top_directional_symbols,
    get_symbol_changes,
)

from services.smc_breakout import (
    run_smc_breakout_engine as _run_smc_breakout_engine,
    create_report_chart as _create_smc_impulse_chart,
)

from services.telegram import (
    send_ordered_images,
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
            "last_reported_direction_by_symbol": {},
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


# Impulse MACD chart calculation and rendering
# ============================================================

def _create_impulse_macd_chart(
    symbol: str,
    candles: List[dict],
    direction: str,
    limit: int = 100,
) -> str:
    """
    Render the canonical Impulse MACD engine output.

    IMPORTANT:
    - Calculate MD/Signal once over the complete supplied closed-candle
      history (warm-up included).
    - Only then crop the visible chart window.
    - MD remains exactly zero wherever the official LazyBear formula is neutral.
    - Transition markers use the same latest-valid-candle state rules as the
      signal detector: MD == 0 and MD == Signal candles are skipped.
    """
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np

    if limit < 2:
        raise ValueError("Impulse MACD chart limit must be at least 2")

    if len(candles) < 34 + 9 + 1:
        raise ValueError(
            f"{symbol}: insufficient closed candles for Impulse MACD chart"
        )

    highs = [float(candle["high"]) for candle in candles]
    lows = [float(candle["low"]) for candle in candles]
    closes = [float(candle["close"]) for candle in candles]

    # One authoritative calculation shared with the signal detector.
    md, signal_line, _histogram = _calculate_impulse_macd_core(
        highs=highs,
        lows=lows,
        closes=closes,
        length_ma=34,
        length_signal=9,
    )

    start = max(0, len(candles) - limit)
    visible_md = md[start:]
    visible_signal = signal_line[start:]
    x_values = np.arange(start, len(candles))

    if not np.any(np.isfinite(visible_md)) or not np.any(np.isfinite(visible_signal)):
        raise ValueError(f"{symbol}: Impulse MACD values unavailable")

    fig, ax = plt.subplots(figsize=(12, 5), dpi=130)

    try:
        ax.plot(
            x_values,
            visible_md,
            label="Impulse MACD (MD)",
            linewidth=1.8,
        )
        ax.plot(
            x_values,
            visible_signal,
            label="Impulse MACD Signal",
            linewidth=1.6,
        )

        # Visually identify the two explicitly neutral states:
        # MD == 0 is LazyBear's in-range neutral state;
        # MD == Signal is the scanner's exact equal-line neutral state.
        visible_zero = np.isfinite(visible_md) & (visible_md == 0.0)
        visible_equal = (
            np.isfinite(visible_md)
            & np.isfinite(visible_signal)
            & (visible_md == visible_signal)
        )

        def _shade_neutral_runs(mask, color, label):
            positions = np.flatnonzero(mask)
            if len(positions) == 0:
                return
            run_start = previous = int(positions[0])
            first_label = label
            for position in positions[1:]:
                position = int(position)
                if position != previous + 1:
                    ax.axvspan(
                        x_values[run_start] - 0.5,
                        x_values[previous] + 0.5,
                        color=color,
                        alpha=0.16,
                        label=first_label,
                        zorder=0,
                    )
                    first_label = None
                    run_start = position
                previous = position
            ax.axvspan(
                x_values[run_start] - 0.5,
                x_values[previous] + 0.5,
                color=color,
                alpha=0.16,
                label=first_label,
                zorder=0,
            )

        _shade_neutral_runs(
            visible_zero, "gray", "Neutral: MD = 0"
        )
        _shade_neutral_runs(
            visible_equal, "orange", "Neutral: MD = Signal"
        )

        zero_positions = x_values[visible_zero]
        if len(zero_positions):
            ax.scatter(
                zero_positions,
                visible_md[visible_zero],
                marker="s",
                s=24,
                color="gray",
                zorder=4,
            )

        equal_positions = x_values[visible_equal]
        if len(equal_positions):
            ax.scatter(
                equal_positions,
                visible_md[visible_equal],
                marker="x",
                s=34,
                color="darkorange",
                zorder=5,
            )

        # Use the same valid-candle classification as the signal engine.
        # MD == 0 (LazyBear neutral) and MD == Signal are skipped.
        valid_positions = get_impulse_macd_valid_positions(
            md,
            signal_line,
        )

        for previous_position, current_position in zip(
            valid_positions,
            valid_positions[1:],
        ):
            previous_index, previous_direction = previous_position
            index, current_direction = current_position

            if index < start or previous_direction == current_direction:
                continue

            current_md = float(md[index])

            if current_direction == "BUY":
                ax.scatter(index, current_md, marker="^", s=85, color="green", zorder=5)
                ax.annotate(
                    "BUY", (index, current_md), xytext=(0, 10),
                    textcoords="offset points", ha="center",
                    fontsize=8, color="green", fontweight="bold",
                )
            else:
                ax.scatter(index, current_md, marker="v", s=85, color="red", zorder=5)
                ax.annotate(
                    "SELL", (index, current_md), xytext=(0, -15),
                    textcoords="offset points", ha="center",
                    fontsize=8, color="red", fontweight="bold",
                )

        ax.axhline(0, linewidth=0.8, alpha=0.6)
        ax.set_title(f"{symbol} | Impulse MACD | 1h")
        ax.set_xlabel("Closed candle index (full-history index)")
        ax.set_ylabel("Impulse MACD value")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        fig.tight_layout()

        file_descriptor, chart_path = tempfile.mkstemp(
            prefix="scanner1_impulse_macd_",
            suffix=".png",
        )
        os.close(file_descriptor)
        fig.savefig(chart_path, format="png", bbox_inches="tight")
        return chart_path

    finally:
        plt.close(fig)



def _create_btc_rsi_chart(candles: List[dict], limit: int = 100, period: int = 14) -> str:
    """Render BTC RSI(14) from closed one-hour candles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if len(candles) < period + 1:
        raise ValueError("Insufficient closed 1h candles for BTC RSI chart")
    closes = np.asarray([float(candle["close"]) for candle in candles], dtype=float)
    rsi_values = calculate_rsi(closes, period=period)
    start = max(0, len(candles) - limit)
    visible = rsi_values[start:]
    x_values = np.arange(start, len(candles))
    if not np.any(np.isfinite(visible)):
        raise ValueError("BTC RSI values unavailable")

    fig, ax = plt.subplots(figsize=(12, 5), dpi=130)
    try:
        ax.plot(x_values, visible, label=f"RSI ({period})", linewidth=1.8)
        ax.axhline(70, linestyle="--", linewidth=1.0, alpha=0.75, label="Overbought 70")
        ax.axhline(30, linestyle="--", linewidth=1.0, alpha=0.75, label="Oversold 30")
        ax.axhline(50, linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_ylim(0, 100)
        ax.set_title(f"{BTC_SYMBOL} | RSI ({period}) | 1h")
        ax.set_xlabel("Closed 1h candle index")
        ax.set_ylabel("RSI")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        fig.tight_layout()
        descriptor, path = tempfile.mkstemp(prefix="scanner1_btc_rsi_1h_", suffix=".png")
        os.close(descriptor)
        fig.savefig(path, format="png", bbox_inches="tight")
        return path
    finally:
        plt.close(fig)


def _create_btc_technical_images() -> List[dict]:
    """Build only the two BTC 1h images attached to Technical Ratings reports."""
    try:
        candles = get_candles(
            symbol=BTC_SYMBOL,
            timeframe="1h",
            limit=300,
            closed_only=True,
        )
    except Exception:
        logger.exception("Could not retrieve BTC closed 1h candles for report images")
        return []

    images = []
    builders = [
        ("Impulse MACD", lambda: _create_impulse_macd_chart(
            symbol=BTC_SYMBOL, candles=candles, direction="VISUAL ONLY", limit=100
        )),
        ("RSI", lambda: _create_btc_rsi_chart(
            candles=candles, limit=100, period=14
        )),
    ]
    for label, builder in builders:
        try:
            images.append({
                "symbol": BTC_SYMBOL,
                "path": builder(),
                "caption": f"BTC | {label} | 1h",
            })
        except Exception:
            logger.exception("Could not create BTC 1h %s report image", label)
    return images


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
                    f"{'🟢' if direction == 'BUY' else '🔴' if direction == 'SELL' else '⚪'} "
                    f"{direction} | {symbol} | "
                    "Impulse MACD 1h"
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


def _create_report_chart_images(
    symbols: List[str],
    direction: str,
) -> List[dict]:
    """
    Build the same combined SMC + Impulse chart for every report symbol.

    Upper panel: last 50 closed 15m price candles and valid SMC boxes.
    Lower panel: closed 1h Impulse MACD, visual-only.
    """
    image_items = []
    for symbol in symbols:
        try:
            chart_path = _create_smc_impulse_chart(
                symbol=symbol,
                direction=direction,
            )
            image_items.append({
                "symbol": symbol,
                "path": chart_path,
                "caption": (
                    f"{'🟢' if direction == 'BUY' else '🔴' if direction == 'SELL' else '⚪'} "
                    f"{direction} | {symbol} | Price + SMC 15m + Impulse MACD 1h"
                ),
            })
        except Exception:
            logger.exception(
                "Could not create combined SMC/Impulse chart for %s",
                symbol,
            )
    return image_items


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

def _get_btc_ratings(symbol: str = BTC_SYMBOL) -> Dict[str, dict]:
    """
    Calculate a reference symbol's ratings for every configured display timeframe.
    5m, 15m, 30m and 1h are used for report confirmation.
    All other timeframes are informational/display-only.
    """

    results = {}

    for timeframe in DISPLAY_TIMEFRAMES:
        logger.info("%s Technical Ratings: %s (internal calculation)", symbol, timeframe)
        try:
            result = _fetch_ratings(symbol, timeframe)
            results[timeframe] = result
            logger.info(
                "%s Technical Ratings %s | MA=%+.3f (%s) | OSC=%+.3f (%s) | ALL=%+.3f (%s)",
                symbol,
                timeframe,
                result["ma_score"], result["ma_rating"],
                result["oscillator_score"], result["oscillator_rating"],
                result["overall_score"], result["all_rating"],
            )
        except Exception as exc:
            # A report-only timeframe failure must not stop the independent
            # BTC trigger timeframes from being calculated and reported.
            logger.exception(
                "%s Technical Ratings calculation failed for %s; continuing other timeframes: %s",
                symbol, timeframe, exc,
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


def _btc_consensus_state(btc_ratings: Dict[str, dict]) -> Optional[str]:
    """
    Classify the four BTC trigger timeframes.
    Returns BUY, SELL, MIXED, or None when any timeframe is unavailable.
    """
    directions = []
    for timeframe in TRIGGER_TIMEFRAMES:
        result = btc_ratings.get(timeframe)
        if not result:
            return None
        directions.append(get_direction(result.get("all_rating")))

    if directions == ["BUY"] * len(TRIGGER_TIMEFRAMES):
        return "BUY"
    if directions == ["SELL"] * len(TRIGGER_TIMEFRAMES):
        return "SELL"
    return "MIXED"


def _btc_consensus_final_line(consensus: Optional[str]) -> str:
    if consensus == "BUY":
        return "🟢 وضعیت چهار تایم‌فریم BTC: هماهنگی صعودی"
    if consensus == "SELL":
        return "🔴 وضعیت چهار تایم‌فریم BTC: هماهنگی نزولی"
    if consensus == "MIXED":
        return "⚪ وضعیت چهار تایم‌فریم BTC: عدم هم‌جهتی"
    return "⚪ وضعیت چهار تایم‌فریم BTC: داده کافی برای تعیین هم‌جهتی موجود نیست"


def _send_btc_mismatch_report(btc_ratings: Dict[str, dict]) -> None:
    """Send exactly one notice when BTC first enters a mixed four-TF state."""
    lines = [
        "⚪ SCANNER 1 | BTC TECHNICAL RATINGS",
        "برای نخستین بار وضعیت عدم هم‌جهتی در چهار تایم‌فریم BTC ثبت شد.",
        "",
    ]
    for timeframe in TRIGGER_TIMEFRAMES:
        result = btc_ratings.get(timeframe) or {}
        rating = result.get("all_rating", "UNAVAILABLE")
        score = _safe_float(result.get("overall_score"))
        value = f"{rating} ({score:+.3f})" if score is not None else str(rating)
        lines.append(f"{timeframe}: {value}")
    lines.extend(["", f"زمان گزارش: {_utc_time()}", _btc_consensus_final_line("MIXED")])
    send_message("\n".join(lines))


def _run_btc_ratings_engine(state: dict) -> None:
    """
    Report each transition into BTC four-timeframe mismatch, and report
    again only when alignment returns (or when aligned direction reverses).
    Missing timeframe data is not treated as a mismatch.
    """
    logger.info("Technical Ratings engine: checking BTC")
    btc_ratings = _get_btc_ratings()
    consensus = _btc_consensus_state(btc_ratings)

    if consensus is None:
        logger.info("BTC Technical Ratings: one or more trigger timeframes unavailable")
        return

    ratings_state = state.setdefault("ratings", {})
    previous_state = ratings_state.get("last_reported_consensus_state")
    if previous_state not in ("BUY", "SELL", "MIXED"):
        # Migrate the previous version's aligned baseline without generating
        # a duplicate report on the first cycle after deployment.
        previous_state = ratings_state.get("last_reported_direction")
        if previous_state not in ("BUY", "SELL"):
            previous_state = None

    if consensus == "MIXED":
        if previous_state == "MIXED":
            logger.info("BTC Technical Ratings remains mixed; duplicate notice suppressed")
            return
        _send_btc_mismatch_report(btc_ratings)
        ratings_state["last_reported_consensus_state"] = "MIXED"
        save_state(state)
        logger.info("BTC four-timeframe mismatch report delivered")
        return

    if previous_state == consensus:
        logger.info("BTC Technical Ratings alignment unchanged (%s)", consensus)
        return

    # An aligned state is reported when alignment returns after mismatch,
    # and on the existing BUY <-> SELL reversal transition.
    if previous_state is None:
        ratings_state["last_reported_consensus_state"] = consensus
        ratings_state["last_reported_direction"] = consensus
        save_state(state)
        logger.info("BTC Technical Ratings baseline established as %s; no report sent", consensus)
        return

    direction = consensus
    ranked_symbols = _get_ranked_symbols(direction, RATINGS_REPORT_SYMBOL_COUNT)
    symbols = [XAUT_SYMBOL, *ranked_symbols]
    ticker_map = get_ticker_map()
    xaut_available = XAUT_SYMBOL in ticker_map
    if not xaut_available:
        logger.warning("XAUT is unavailable; report will mark it unavailable")

    btc_ratings_for_report = _normalize_rating_map(btc_ratings)
    ratings_by_symbol, price_changes = _get_symbol_ratings(symbols)
    message = build_ratings_report(
        direction=direction,
        btc_ratings=btc_ratings_for_report,
        symbols=symbols,
        ratings_by_symbol=ratings_by_symbol,
        price_changes=price_changes,
        xaut_available=xaut_available,
    )

    direction_marker = "🟢" if direction == "BUY" else "🔴"
    message = f"{direction_marker} {message}"
    trigger_summary = "\n".join(
        f"{tf}: {btc_ratings[tf]['all_rating']}"
        for tf in TRIGGER_TIMEFRAMES
    )
    message = (
        message
        + "\n\nتأیید جهت بیت‌کوین:\n"
        + trigger_summary
        + f"\n\nزمان گزارش: {_utc_time()}"
        + "\n"
        + _btc_consensus_final_line(consensus)
    )

    # Keep the existing BTC + XAUT + ranked-symbol chart/report composition.
    chart_symbols = [BTC_SYMBOL, *symbols]
    technical_images = _create_report_chart_images(chart_symbols, direction)
    try:
        # Keep the live-status explanation and button at the top of the report.
        try:
            send_manual_status_button()
        except Exception:
            logger.exception("Could not place the live-status button before Technical Ratings report")

        send_message(message)
        if technical_images:
            send_ordered_images(technical_images)
    finally:
        for item in technical_images:
            path = item.get("path")
            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning("Could not remove temporary BTC report chart: %s", path)

    ratings_state["last_reported_direction"] = direction
    ratings_state["last_reported_consensus_state"] = consensus
    save_state(state)
    logger.info("BTC Technical Ratings report successfully delivered")


def _run_xaut_ratings_engine(state: dict) -> None:
    """
    Independent XAUT Technical Ratings trigger.
    A complete reversal across the same four closed-candle trigger
    timeframes authorizes an XAUT-only report: no BTC or altcoin sections,
    scans, rankings, or charts are included.
    """
    logger.info("Technical Ratings engine: checking XAUT only")
    xaut_ratings = _get_btc_ratings(XAUT_SYMBOL)
    direction = _get_btc_confirmed_direction(xaut_ratings)

    ratings_state = state.setdefault("ratings", {})
    per_symbol = ratings_state.setdefault("last_reported_direction_by_symbol", {})
    previous_direction = per_symbol.get(XAUT_SYMBOL)

    if direction is None:
        logger.info("XAUT Technical Ratings trigger timeframes are not aligned")
        return

    if previous_direction not in ("BUY", "SELL"):
        per_symbol[XAUT_SYMBOL] = direction
        save_state(state)
        logger.info("XAUT Technical Ratings baseline established as %s; no report sent", direction)
        return

    if previous_direction == direction:
        logger.info("XAUT Technical Ratings direction unchanged (%s)", direction)
        return

    ratings_by_symbol, price_changes = _get_symbol_ratings([XAUT_SYMBOL])
    xaut_ratings_for_report = _normalize_rating_map(xaut_ratings)
    marker = "🟢" if direction == "BUY" else "🔴"
    lines = [
        f"{marker} SCANNER 1 | XAUT TECHNICAL RATINGS",
        f"دارایی مرجع: طلا | {XAUT_SYMBOL}",
        f"جهت تأییدشده: {direction}",
        "",
        "━━━━━━━━━━━━━━━━━━",
        f"🥇 XAUT — {XAUT_SYMBOL}",
    ]
    for timeframe in DISPLAY_TIMEFRAMES:
        result = xaut_ratings_for_report.get(timeframe)
        rating = result.get("rating", "UNAVAILABLE") if result else "UNAVAILABLE"
        score = result.get("overall_score") if result else None
        if score is not None:
            try:
                rating = f"{rating} ({float(score):+.3f})"
            except (TypeError, ValueError):
                pass
        lines.append(f"{timeframe}: {rating}")

    changes = price_changes.get(XAUT_SYMBOL, {})
    one_hour = changes.get("1h")
    daily = changes.get("24h")
    lines.extend([
        "",
        f"تغییر ۱ ساعته: {one_hour:+.2f}%" if one_hour is not None else "تغییر ۱ ساعته: ناموجود",
        f"تغییر ۲۴ ساعته: {daily:+.2f}%" if daily is not None else "تغییر ۲۴ ساعته: ناموجود",
        "",
        "تأیید جهت در تایم‌فریم‌های محرک:",
    ])
    lines.extend(
        f"{tf}: {xaut_ratings[tf]['all_rating']}"
        for tf in TRIGGER_TIMEFRAMES
    )
    lines.extend(["", f"زمان گزارش: {_utc_time()}", "Scanner 1 | Kraken Futures"])

    chart_images = _create_report_chart_images([XAUT_SYMBOL], direction)
    try:
        send_message("\n".join(lines))
        if chart_images:
            send_ordered_images(chart_images)
    finally:
        for item in chart_images:
            path = item.get("path")
            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning("Could not remove temporary XAUT report chart: %s", path)

    per_symbol[XAUT_SYMBOL] = direction
    save_state(state)
    logger.info("XAUT-only Technical Ratings report successfully delivered")


def run_ratings_engine(state: dict) -> None:
    """Run the BTC Technical Ratings engine only; XAUT is report-only."""
    try:
        _run_btc_ratings_engine(state)
    except Exception:
        logger.exception("BTC Technical Ratings engine failed")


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
    image_items = []
    ranking_direction = "BUY"
    chart_symbols = [BTC_SYMBOL, XAUT_SYMBOL]

    # Charts are generated after the 12 report symbols are selected.
    manual_consensus = None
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
            btc_headline = "⚪ BTC | عدم هم‌جهتی"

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

        # Manual status always includes BTC + XAUT + ten ranked symbols.
        # The same combined chart format is used in manual and automatic reports.
        chart_symbols = [BTC_SYMBOL, XAUT_SYMBOL, *ranked_symbols]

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
    # Keep the four-timeframe consensus as the final line of every manual ratings report.
    report_sections.append(
        _btc_consensus_final_line(manual_consensus)
    )

    # Keep the live-status explanation and button only at the beginning.
    try:
        send_manual_status_button()
    except Exception:
        logger.exception("Could not place the live-status button before manual report")

    # Send the complete text before spending time on any chart requests.
    try:
        send_message("\n".join(report_sections))
        logger.info("Manual Technical Ratings text report sent")
    except Exception:
        logger.exception("Could not send manual Technical Ratings text report")

    # Chart creation starts only after the text delivery attempt. Each symbol
    # is isolated inside _create_report_chart_images, so one bad chart cannot
    # stop the remaining symbols.
    try:
        image_items = _create_report_chart_images(
            chart_symbols,
            ranking_direction,
        )
    except Exception:
        logger.exception("Manual report chart generation failed unexpectedly")
        image_items = []

    try:
        if image_items:
            send_ordered_images(image_items)
            logger.info(
                "Manual Technical Ratings chart delivery completed: %s/%s images",
                len(image_items),
                len(image_items),
            )
        else:
            logger.error(
                "Manual Technical Ratings report has no chart images to send"
            )
    except Exception:
        logger.exception(
            "Could not deliver manual Technical Ratings chart images "
            "(%s images were generated)",
            len(image_items),
        )

    finally:
        for item in image_items:
            path = item.get("path")
            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    logger.warning("Could not remove temporary status chart: %s", path)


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
