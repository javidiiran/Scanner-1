
#!/usr/bin/env python3
"""Scanner 1 - Kraken Futures SMC-first reporting scanner.

BTC-authorized SMC 15m order-block breakouts are the sole automatic report
trigger. Technical Ratings are display-only context inside the SMC report.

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
    STATE_FILE,
)



from indicators.macd import (
    calculate_impulse_macd as _calculate_impulse_macd_core,
    get_impulse_macd_valid_positions,
)

from services.market_data import (
    get_candles,
)

from services.smc_breakout import (
    run_smc_breakout_engine as _run_smc_breakout_engine,
    create_report_chart as _create_smc_impulse_chart,
)

from services.telegram import send_engine_error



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
        data.pop("ratings", None)

        for engine in ("smc",):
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
    """Run the sole active Scanner 1 reporting engine: SMC breakout."""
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
    Run the single SMC reporting engine on a fixed cadence.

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
    Continuous SMC-first Scanner 1.

    - SMC is the only automatic reporting trigger.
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
    logger.info("Reporting engine: BTC-authorized SMC breakout")
    logger.info("=" * 60)

    workers = [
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
