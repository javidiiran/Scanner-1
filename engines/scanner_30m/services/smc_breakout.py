"""
Scanner 1 - Independent SMC Order-Block first-close breakout alerts.

The LuxAlgo SMC Order Block extraction below is ported from the user's
Scanner 10.3 implementation. FVGs are disabled. Technical Ratings are
calculated only as informational text inside the SMC report; they never gate,
modify, delay, or authorize an SMC event.

Only fully closed 1-hour Kraken Futures candles are evaluated.
A breakout is eligible only on the first closed candle AFTER the box's
creation candle: BUY closes above a valid bullish/blue box; SELL closes
below a valid bearish/red box.
"""
from __future__ import annotations

import logging
import math
import os
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional

from config import BTC_SYMBOL, XAUT_SYMBOL

from services.market_data import (
    get_all_tickers,
    get_all_tradeable_symbols,
    get_candles,
    get_rating_candles,
)
from services.telegram import send_message, send_ordered_images
from indicators.macd import calculate_impulse_macd
from indicators.technical_ratings import calculate_technical_ratings


LOG = logging.getLogger("scanner1.smc")

TF = "30m"
INTERVAL_MS = 1800000
CANDLE_LIMIT = 5000
MIN_CANDLES = 220
SMC_OB_ATR_LENGTH = 200
SMC_INTERNAL_ENABLED = True
SMC_SWING_ENABLED = True
SMC_INTERNAL_LENGTH = 5
SMC_SWING_LENGTH = 50
SMC_OB_DISPLAY_COUNT = 5
SMC_MAX_ACTIVE_OBS = 100
SMC_SCAN_WORKERS = max(
    2,
    min(24, int(os.getenv("SMC_SCAN_WORKERS", "12"))),
)
SMC_ALERT_COOLDOWN_MS = 60 * 60 * 1000


@dataclass(frozen=True)
class Candle:
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class OrderBlock:
    # Preserve LuxAlgo's raw parsedHighs/parsedLows order, including its
    # deliberate high-volatility swap. Do not normalize these fields.
    bar_high: float
    bar_low: float
    bias: int
    source_index: int
    created_index: int


def true_ranges(candles: list[Candle]) -> list[float]:
    values = []
    for index, candle in enumerate(candles):
        if index == 0:
            values.append(candle.high - candle.low)
        else:
            previous_close = candles[index - 1].close
            values.append(max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            ))
    return values


def rma(values: list[float], length: int) -> list[Optional[float]]:
    output: list[Optional[float]] = [None] * len(values)
    if len(values) < length:
        return output

    current = sum(values[:length]) / length
    output[length - 1] = current
    for index in range(length, len(values)):
        current = (
            current * (length - 1) + values[index]
        ) / length
        output[index] = current
    return output


def pine_leg_values(
    candles: list[Candle],
    length: int,
) -> list[int]:
    """Port LuxAlgo's leg(size) pivot-state calculation on closed candles."""
    count = len(candles)
    legs = [0] * count
    state = 0
    highs = [candle.high for candle in candles]
    lows = [candle.low for candle in candles]

    for index in range(count):
        if index >= length:
            pivot_index = index - length
            recent_high = max(highs[index - length + 1:index + 1])
            recent_low = min(lows[index - length + 1:index + 1])
            new_leg_high = highs[pivot_index] > recent_high
            new_leg_low = lows[pivot_index] < recent_low

            if new_leg_high:
                state = 0
            elif new_leg_low:
                state = 1

        legs[index] = state

    return legs


def pine_pivot_levels(
    candles: list[Candle],
    length: int,
) -> tuple[list[Optional[float]], list[Optional[float]]]:
    """Return current LuxAlgo pivot-high/low values on every chart bar."""
    legs = pine_leg_values(candles, length)
    highs = [candle.high for candle in candles]
    lows = [candle.low for candle in candles]
    output_high: list[Optional[float]] = [None] * len(candles)
    output_low: list[Optional[float]] = [None] * len(candles)
    pivot_high = None
    pivot_low = None
    previous_leg = legs[0] if legs else 0

    for index in range(1, len(candles)):
        if legs[index] != previous_leg:
            candidate = index - length
            if candidate >= 0:
                if legs[index] == 1:
                    pivot_low = lows[candidate]
                else:
                    pivot_high = highs[candidate]

        previous_leg = legs[index]
        output_high[index] = pivot_high
        output_low[index] = pivot_low

    if output_high:
        output_high[0] = None
        output_low[0] = None

    return output_high, output_low


def build_order_blocks(
    candles: list[Candle],
    length: int = SMC_INTERNAL_LENGTH,
    kind: str = "internal",
) -> list[tuple[str, OrderBlock]]:
    """
    Port Scanner 10.3 LuxAlgo structure gating, OB extraction, storage,
    HIGHLOW mitigation and newest-five display selection.
    """
    count = len(candles)
    if count < max(SMC_OB_ATR_LENGTH, length) + 2:
        return []

    atr = rma(true_ranges(candles), SMC_OB_ATR_LENGTH)
    parsed_high = []
    parsed_low = []

    for index, candle in enumerate(candles):
        high_volatility = (
            atr[index] is not None
            and (candle.high - candle.low) >= 2.0 * atr[index]
        )
        # LuxAlgo deliberately swaps these parsed values on high-volatility bars.
        parsed_high.append(
            candle.low if high_volatility else candle.high
        )
        parsed_low.append(
            candle.high if high_volatility else candle.low
        )

    legs = pine_leg_values(candles, length)

    if kind == "internal":
        swing_high_levels, swing_low_levels = pine_pivot_levels(
            candles,
            SMC_SWING_LENGTH,
        )
    else:
        swing_high_levels = swing_low_levels = None

    pivot_high = None
    pivot_low = None
    pivot_high_index = -1
    pivot_low_index = -1
    pivot_high_crossed = False
    pivot_low_crossed = False
    active: list[OrderBlock] = []
    previous_leg = legs[0]

    for index in range(1, count):
        if legs[index] != previous_leg:
            candidate = index - length
            if candidate >= 0:
                if legs[index] == 1:
                    pivot_low = candles[candidate].low
                    pivot_low_index = candidate
                    pivot_low_crossed = False
                else:
                    pivot_high = candles[candidate].high
                    pivot_high_index = candidate
                    pivot_high_crossed = False

        previous_leg = legs[index]

        # LuxAlgo's mandatory internal confluence gate:
        # internal pivot must differ from current swing pivot.
        high_extra = (
            kind != "internal"
            or (
                pivot_high is not None
                and swing_high_levels[index] is not None
                and pivot_high != swing_high_levels[index]
            )
        )
        low_extra = (
            kind != "internal"
            or (
                pivot_low is not None
                and swing_low_levels[index] is not None
                and pivot_low != swing_low_levels[index]
            )
        )

        # Structure break stores the extremal parsed candle from pivot bar
        # up to (excluding) the current structure-break candle.
        if (
            high_extra
            and pivot_high is not None
            and not pivot_high_crossed
            and candles[index - 1].close <= pivot_high
            and candles[index].close > pivot_high
        ):
            pivot_high_crossed = True
            if index > pivot_high_index:
                source_index = min(
                    range(max(0, pivot_high_index), index),
                    key=lambda item: parsed_low[item],
                )
                active.insert(0, OrderBlock(
                    parsed_high[source_index],
                    parsed_low[source_index],
                    1,
                    source_index,
                    index,
                ))
                if len(active) > SMC_MAX_ACTIVE_OBS:
                    active.pop()

        if (
            low_extra
            and pivot_low is not None
            and not pivot_low_crossed
            and candles[index - 1].close >= pivot_low
            and candles[index].close < pivot_low
        ):
            pivot_low_crossed = True
            if index > pivot_low_index:
                source_index = max(
                    range(max(0, pivot_low_index), index),
                    key=lambda item: parsed_high[item],
                )
                active.insert(0, OrderBlock(
                    parsed_high[source_index],
                    parsed_low[source_index],
                    -1,
                    source_index,
                    index,
                ))
                if len(active) > SMC_MAX_ACTIVE_OBS:
                    active.pop()

        # Scanner 10.3 HIGHLOW mitigation is strict and preserves raw fields.
        survivors = []
        for block in active:
            invalid = (
                block.bias == -1
                and candles[index].high > block.bar_high
            ) or (
                block.bias == 1
                and candles[index].low < block.bar_low
            )
            if not invalid:
                survivors.append(block)
        active = survivors

    return [
        (kind, block)
        for block in active[:SMC_OB_DISPLAY_COUNT]
    ]


def build_all_smc_boxes(
    candles: list[Candle],
) -> list[tuple[str, OrderBlock]]:
    """Build only the valid Internal and Swing OB boxes; FVG is disabled."""
    boxes: list[tuple[str, OrderBlock]] = []

    if SMC_INTERNAL_ENABLED:
        boxes.extend(build_order_blocks(
            candles,
            SMC_INTERNAL_LENGTH,
            "internal",
        ))

    if SMC_SWING_ENABLED:
        boxes.extend(build_order_blocks(
            candles,
            SMC_SWING_LENGTH,
            "swing",
        ))

    return boxes


def ob_price_bounds(block: OrderBlock) -> tuple[float, float]:
    """Geometric price interval, independent of LuxAlgo's raw field order."""
    return (
        min(block.bar_high, block.bar_low),
        max(block.bar_high, block.bar_low),
    )


def first_post_creation_breakout(
    block: OrderBlock,
    candles: list[Candle],
) -> Optional[tuple[int, str]]:
    """
    Return the first post-creation closed candle that closes beyond the box.

    The box-creation candle is never eligible. The first breakout must also
    be the latest closed candle in this scan cycle; older historical breaks
    are not replayed as fresh alerts.
    """
    if not candles or block.created_index >= len(candles) - 1:
        return None

    low, high = ob_price_bounds(block)
    for index in range(block.created_index + 1, len(candles)):
        candle = candles[index]
        if block.bias == 1 and candle.close > high:
            return (index, "BUY")
        if block.bias == -1 and candle.close < low:
            return (index, "SELL")

    return None


def _fetch_closed_smc_candles(symbol: str) -> list[Candle]:
    """
    Fetch full SMC history, but verify the live edge independently.

    Kraken's large historical chart response can lag its short recent-window
    response. Use a fresh recent-window request as the authoritative live
    edge, merge it with the long history by candle timestamp, and never use
    an unfinished or stale candle as a breakout trigger.
    """
    last_error = None

    for attempt in range(1, 4):
        try:
            # Fetch enough history for the existing LuxAlgo OB extraction.
            history_rows = get_candles(
                symbol=symbol,
                timeframe=TF,
                limit=CANDLE_LIMIT,
                closed_only=True,
            )

            # Independently verify the latest closed candle with a much
            # smaller request, avoiding reliance on the large chart response.
            recent_rows = get_candles(
                symbol=symbol,
                timeframe=TF,
                limit=max(MIN_CANDLES + 20, 300),
                closed_only=True,
            )

            def to_candle(row: dict) -> Candle:
                return Candle(
                    time=int(row["time"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row.get("volume", 0.0) or 0.0),
                )

            history = [to_candle(row) for row in history_rows]
            recent = [to_candle(row) for row in recent_rows]

            if len(history) < MIN_CANDLES:
                raise RuntimeError(
                    f"{symbol}: insufficient closed 30m history ({len(history)})"
                )
            if len(recent) < MIN_CANDLES:
                raise RuntimeError(
                    f"{symbol}: insufficient recent closed 30m candles ({len(recent)})"
                )

            now_ms = int(time.time() * 1000)
            expected_latest = (
                (now_ms // INTERVAL_MS) * INTERVAL_MS
                - INTERVAL_MS
            )
            recent_latest = max(candle.time for candle in recent)
            delay_ms = expected_latest - recent_latest
            # Up to three complete 30m candles of lag are acceptable.
            # Any amount beyond three candles (even a partial fourth candle) is rejected.
            delay_candles = (
                0 if delay_ms <= 0
                else math.ceil(delay_ms / INTERVAL_MS)
            )

            if delay_ms < 0:
                raise RuntimeError(
                    f"{symbol}: future-dated 30m candle "
                    f"(latest={recent_latest}, expected={expected_latest})"
                )
            if delay_candles > 3:
                raise RuntimeError(
                    f"{symbol}: delayed recent 30m candles "
                    f"(latest={recent_latest}, expected={expected_latest}, "
                    f"delay_min={delay_ms / 60000:.1f}, "
                    f"delay_candles={delay_candles}; maximum_allowed=3)"
                )

            # The short-window response is authoritative at the live edge.
            # Merge it into the long history so a lagging large response
            # cannot hide the latest closed BTC candle.
            merged = {candle.time: candle for candle in history}
            merged.update({candle.time: candle for candle in recent})
            candles = sorted(merged.values(), key=lambda item: item.time)

            if len(candles) < MIN_CANDLES:
                raise RuntimeError(
                    f"{symbol}: insufficient merged closed 30m candles ({len(candles)})"
                )

            # Older Kraken history can contain missing intervals even when
            # the live window is healthy. A gap anywhere in 5,000 candles
            # must not disable BTC SMC indefinitely: retain only the newest
            # contiguous segment, while still requiring enough closed bars
            # for the 200-period ATR and LuxAlgo structure calculations.
            gap_positions = []
            for index in range(1, len(candles)):
                previous = candles[index - 1]
                current = candles[index]
                if current.time <= previous.time:
                    raise RuntimeError(
                        f"{symbol}: non-increasing 30m candle timestamps"
                    )
                if current.time - previous.time != INTERVAL_MS:
                    gap_positions.append(index)

            if gap_positions:
                last_gap = gap_positions[-1]
                discarded = last_gap
                candles = candles[last_gap:]
                LOG.warning(
                    "%s: ignored %d older 30m candles before historical gap; "
                    "using newest contiguous segment (%d candles)",
                    symbol,
                    discarded,
                    len(candles),
                )

            if len(candles) < MIN_CANDLES:
                raise RuntimeError(
                    f"{symbol}: newest contiguous 30m segment is too short "
                    f"after candle gap ({len(candles)}; need {MIN_CANDLES})"
                )

            LOG.info(
                "%s: SMC 30m data verified; latest_closed=%s; "
                "large_history_latest=%s; recent_window_latest=%s; "
                "contiguous_candles=%d",
                symbol,
                datetime.fromtimestamp(recent_latest / 1000, tz=timezone.utc).isoformat(),
                datetime.fromtimestamp(max(c.time for c in history) / 1000, tz=timezone.utc).isoformat(),
                datetime.fromtimestamp(recent_latest / 1000, tz=timezone.utc).isoformat(),
                len(candles),
            )
            return candles

        except RuntimeError as exc:
            last_error = exc
            if attempt == 3:
                raise
            LOG.warning(
                "%s; retrying independent recent-window verification (%d/3)",
                exc,
                attempt + 1,
            )
            time.sleep(2)

    raise RuntimeError(
        str(last_error) if last_error else
        f"{symbol}: closed 30m candle fetch failed"
    )


def _create_smc_50_candle_chart(
    symbol: str,
    candles: list[Candle],
    boxes: list[tuple[str, OrderBlock]],
    direction: str,
    impulse_candles: Optional[list[dict]] = None,
) -> str:
    """Render 50 closed 30m candles with SMC boxes and aligned indicator panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np

    visible_count = 50
    start = max(0, len(candles) - visible_count)
    visible = candles[start:]
    if len(visible) < visible_count:
        raise ValueError(f"{symbol}: fewer than 50 closed 30m candles for SMC chart")

    # Use the same 30m price history for the lower indicator panels.
    indicator_source = impulse_candles or [
        {
            "high": item.high,
            "low": item.low,
            "close": item.close,
            "volume": item.volume,
        }
        for item in candles
    ]
    if len(indicator_source) < visible_count:
        raise ValueError(f"{symbol}: fewer than 50 closed 30m candles for indicator panels")

    highs = [float(item["high"]) for item in indicator_source]
    lows = [float(item["low"]) for item in indicator_source]
    closes = [float(item["close"]) for item in indicator_source]
    md, signal_line, histogram = calculate_impulse_macd(
        highs=highs,
        lows=lows,
        closes=closes,
        length_ma=34,
        length_signal=9,
    )
    indicator_start = max(0, len(indicator_source) - visible_count)
    visible_md = md[indicator_start:]
    visible_signal = signal_line[indicator_start:]
    visible_histogram = histogram[indicator_start:]
    if len(visible_md) != visible_count:
        raise ValueError(f"{symbol}: 30m Impulse MACD does not align to 50 candles")

    # RSI(14), calculated on the full closed-candle history before cropping.
    changes = np.diff(np.asarray(closes, dtype=float), prepend=np.nan)
    gains = np.where(np.isfinite(changes), np.maximum(changes, 0.0), 0.0)
    losses = np.where(np.isfinite(changes), np.maximum(-changes, 0.0), 0.0)
    avg_gain = np.full(len(closes), np.nan, dtype=float)
    avg_loss = np.full(len(closes), np.nan, dtype=float)
    if len(closes) >= 15:
        avg_gain[14] = float(np.mean(gains[1:15]))
        avg_loss[14] = float(np.mean(losses[1:15]))
        for index in range(15, len(closes)):
            avg_gain[index] = (avg_gain[index - 1] * 13 + gains[index]) / 14
            avg_loss[index] = (avg_loss[index - 1] * 13 + losses[index]) / 14
    rsi = np.full(len(closes), 50.0, dtype=float)
    valid = np.isfinite(avg_gain) & np.isfinite(avg_loss)
    nonzero_loss = valid & (avg_loss > 0)
    rsi[nonzero_loss] = 100.0 - (
        100.0 / (1.0 + avg_gain[nonzero_loss] / avg_loss[nonzero_loss])
    )
    zero_loss = valid & (avg_loss == 0) & (avg_gain > 0)
    rsi[zero_loss] = 100.0
    flat = valid & (avg_loss == 0) & (avg_gain == 0)
    rsi[flat] = 50.0
    visible_rsi = rsi[-visible_count:]

    volumes = [float(item.volume) for item in visible]
    x_values = list(range(visible_count))
    fig, (ax, impulse_ax, rsi_ax, volume_ax) = plt.subplots(
        4, 1,
        figsize=(14, 13),
        dpi=140,
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.5, 1.0, 0.9]},
    )
    try:
        for x, candle in enumerate(visible):
            rising = candle.close >= candle.open
            candle_color = "#159447" if rising else "#d93636"
            ax.vlines(x, candle.low, candle.high, color=candle_color, linewidth=1.0, zorder=3)
            body_low = min(candle.open, candle.close)
            body_height = abs(candle.close - candle.open)
            if body_height == 0:
                body_height = max((candle.high - candle.low) * 0.002, 1e-12)
            ax.add_patch(Rectangle(
                (x - 0.32, body_low),
                0.64,
                body_height,
                facecolor=candle_color,
                edgecolor=candle_color,
                linewidth=0.8,
                zorder=4,
            ))

        for kind, block in boxes:
            if block.created_index >= len(candles):
                continue
            breakout = first_post_creation_breakout(block, candles)
            breakout_index = breakout[0] if breakout is not None else None
            if breakout_index is not None and breakout_index < start:
                continue
            box_start = max(0, block.created_index - start)
            box_end = (
                min(len(visible) - 1, breakout_index - start)
                if breakout_index is not None
                else len(visible) - 1
            )
            if box_start > box_end:
                continue
            box_low, box_high = ob_price_bounds(block)
            box_color = "#1687ff" if block.bias == 1 else "#e53935"
            kind_label = "Internal" if kind == "internal" else "Swing"
            ax.add_patch(Rectangle(
                (box_start - 0.35, box_low),
                max(0.7, box_end - box_start + 0.7),
                box_high - box_low,
                facecolor=box_color,
                edgecolor=box_color,
                linewidth=1.2,
                alpha=0.16,
                zorder=1,
            ))
            ax.text(
                box_start + 0.2, box_high,
                f"{kind_label} {'Bullish' if block.bias == 1 else 'Bearish'} OB",
                fontsize=7, color=box_color, va="bottom", zorder=5,
            )
            if breakout is not None:
                marker_x = breakout_index - start
                marker_y = visible[marker_x].close
                ax.scatter(
                    [marker_x], [marker_y],
                    marker="^" if breakout[1] == "BUY" else "v",
                    s=65, color=box_color, edgecolors="black",
                    linewidths=0.45, zorder=7,
                    label=f"{kind_label} {breakout[1]} breakout",
                )

        tick_positions = list(range(0, visible_count, 5))
        tick_labels = [
            datetime.fromtimestamp(visible[i].time / 1000, tz=timezone.utc).strftime("%m-%d %H:%M")
            for i in tick_positions
        ]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=35, ha="right")
        ax.set_title(
            f"{symbol} | Price + SMC Order Blocks | 30m | "
            f"Last 50 closed candles | {direction}"
        )
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.22)

        impulse_colors = [
            "#159447" if value >= 0 else "#d93636"
            for value in visible_histogram
        ]
        impulse_ax.bar(
            x_values, visible_histogram, width=0.68,
            color=impulse_colors, alpha=0.38, label="Impulse Histogram",
        )
        impulse_ax.plot(x_values, visible_md, linewidth=1.5, label="Impulse MD")
        impulse_ax.plot(x_values, visible_signal, linewidth=1.3, label="Impulse Signal")
        impulse_ax.axhline(0, linewidth=0.8, alpha=0.6)
        impulse_ax.set_title("Impulse MACD (LazyBear) | 30m")
        impulse_ax.grid(True, alpha=0.22)
        impulse_ax.legend(loc="upper left", fontsize=8, ncol=3)

        visible_rsi = visible_rsi[-visible_count:]
        rsi_ax.plot(x_values, visible_rsi, linewidth=1.4, label="RSI 14")
        rsi_ax.axhline(70, linestyle="--", linewidth=0.8, alpha=0.7)
        rsi_ax.axhline(50, linestyle=":", linewidth=0.8, alpha=0.6)
        rsi_ax.axhline(30, linestyle="--", linewidth=0.8, alpha=0.7)
        rsi_ax.set_ylim(0, 100)
        rsi_ax.set_title("RSI 14 | 30m")
        rsi_ax.grid(True, alpha=0.22)
        rsi_ax.legend(loc="upper left", fontsize=8)

        volume_colors = [
            "#159447" if candle.close >= candle.open else "#d93636"
            for candle in visible
        ]
        volume_ax.bar(x_values, volumes, color=volume_colors, width=0.68, alpha=0.65)
        volume_ax.set_title("Volume | 30m")
        volume_ax.set_ylabel("Volume")
        volume_ax.grid(True, alpha=0.22)
        volume_ax.set_xlabel("UTC time")

        fig.tight_layout()
        descriptor, path = tempfile.mkstemp(prefix="scanner1_smc_50c_30m_", suffix=".png")
        os.close(descriptor)
        fig.savefig(path, format="png", bbox_inches="tight")
        return path
    finally:
        plt.close(fig)

def create_report_chart(
    symbol: str,
    direction: str = "STATUS",
) -> str:
    """
    Build the common report chart for any symbol:
    latest 50 closed 30m price candles with valid SMC boxes and
    aligned Impulse MACD, RSI, and volume panels.
    """
    # Report images need enough recent history to calculate the SMC
    # ATR/structure, but do not need the scanner's full 5,000-candle
    # detection window. Keep this chart-only fetch bounded and independent
    # from the live breakout scanner's data path.
    rows = get_candles(
        symbol=symbol,
        timeframe=TF,
        limit=max(MIN_CANDLES + 20, 300),
        closed_only=True,
    )
    candles = [
        Candle(
            time=int(row["time"]),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row.get("volume", 0.0) or 0.0),
        )
        for row in rows
    ]
    # A report chart only needs 50 closed price candles. SMC boxes are
    # calculated from whatever history Kraken returned; a short history may
    # yield fewer/no boxes, but must not suppress the price chart itself.
    if len(candles) < 50:
        raise RuntimeError(
            f"{symbol}: fewer than 50 closed 30m candles for report chart "
            f"({len(candles)})"
        )

    # Do not reject report-only history for gaps. Kraken can omit intervals
    # with no trades; the available closed candles are still chartable.
    boxes = build_all_smc_boxes(candles)

    # Indicator panels are visual-only. Their data/API failure must never
    # prevent the primary 30m price + SMC chart from being delivered.
    impulse_candles = None
    try:
        impulse_candles = get_candles(
            symbol=symbol,
            timeframe=TF,
            limit=300,
            closed_only=True,
        )
    except Exception:
        LOG.exception(
            "%s: could not fetch visual-only 30m Impulse MACD candles; "
            "creating the price/SMC chart without that panel",
            symbol,
        )
    return _create_smc_50_candle_chart(
        symbol=symbol,
        candles=candles,
        boxes=boxes,
        direction=direction,
        impulse_candles=impulse_candles,
    )


def _scan_symbol(
    symbol: str,
    required_direction: Optional[str] = None,
    lookback: int = 1,
) -> Optional[dict]:
    """
    BTC uses the default one-candle window. Other symbols are checked across
    their latest three closed 30m candles after BTC authorizes the report.
    Only events matching required_direction qualify when it is supplied.
    """
    candles = _fetch_closed_smc_candles(symbol)
    boxes = build_all_smc_boxes(candles)
    if not boxes:
        return None

    latest_index = len(candles) - 1
    first_eligible_index = max(0, latest_index - max(1, int(lookback)) + 1)
    candidates = []

    for kind, block in boxes:
        breakout = first_post_creation_breakout(block, candles)
        if breakout is None:
            continue

        breakout_index, direction = breakout
        if breakout_index < first_eligible_index:
            continue
        if required_direction and direction != required_direction:
            continue

        breakout_candle = candles[breakout_index]
        low, high = ob_price_bounds(block)
        distance = (
            breakout_candle.close - high
            if direction == "BUY"
            else low - breakout_candle.close
        )
        creation_time = candles[block.created_index].time
        source_time = candles[block.source_index].time
        event_id = (
            f"{kind}:{block.bias}:{source_time}:"
            f"{creation_time}:{breakout_candle.time}"
        )

        candidates.append({
            "symbol": symbol,
            "direction": direction,
            "kind": kind,
            "bias": block.bias,
            "low": low,
            "high": high,
            "close": breakout_candle.close,
            "candle_time": breakout_candle.time,
            "creation_time": creation_time,
            "event_id": event_id,
            "distance": distance,
        })

    if not candidates:
        return None

    # One event per symbol per cycle: nearest breakout boundary first,
    # then the newest-created box if distances are equal.
    candidates.sort(
        key=lambda item: (
            item["distance"],
            -item["creation_time"],
        )
    )
    selected = candidates[0]
    # Carry chart inputs out of the worker; Matplotlib rendering is done
    # sequentially by the engine to avoid concurrent pyplot access.
    selected["_chart_candles"] = candles
    selected["_chart_boxes"] = boxes
    return selected


def _format_utc(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(
        timestamp_ms / 1000,
        tz=timezone.utc,
    ).strftime("%Y-%m-%d %H:%M:%S UTC")


def _format_percent(value: Optional[float]) -> str:
    if value is None:
        return "ناموجود"
    return f"{value:+.2f}%"


def _build_alert_message(
    btc_event: dict,
    altcoin_events: list[dict],
    ratings_by_symbol: Optional[dict] = None,
) -> str:
    is_buy = btc_event["direction"] == "BUY"
    marker = "🟢" if is_buy else "🔴"
    box_color = "آبی / صعودی" if is_buy else "قرمز / نزولی"
    box_kind = (
        "Internal Order Block"
        if btc_event["kind"] == "internal"
        else "Swing Order Block"
    )

    lines = [
        f"📦 SCANNER 1 | SMC ORDER-BLOCK BREAKOUT | {TF}",
        f"موتور مستقل SMC: {TF}",
        f"فقط کندل‌های بسته‌شده {TF}",
        f"محرک گزارش: شکست معتبر BTC روی آخرین کندل بسته‌شده {TF}",
        "",
        f"{marker} {btc_event['direction']} | {btc_event['symbol']} (BTC)",
        f"نوع باکس: {box_kind} | رنگ: {box_color}",
        f"محدوده باکس: {btc_event['low']:.10g} تا {btc_event['high']:.10g}",
        f"قیمت بسته‌شدن کندل شکست: {btc_event['close']:.10g}",
        f"زمان تشکیل باکس: {_format_utc(btc_event['creation_time'])}",
        f"زمان کندل شکست: {_format_utc(btc_event['candle_time'])}",
        f"ریت تکنیکال: {_format_smc_rating_circles((ratings_by_symbol or {}).get(btc_event['symbol']))}",
        "",
        f"📋 ارزهای دارای شکست SMC هم‌جهت با BTC در سه کندل بسته‌شده اخیر ({len(altcoin_events)} نماد)",
        (
            "مرتب‌سازی: بیشترین رشد روزانه به کمترین"
            if is_buy
            else "مرتب‌سازی: بیشترین نزول روزانه به کمترین"
        ),
        "🟢 BUY | 🔴 SELL",
    ]

    for index, event in enumerate(altcoin_events, start=1):
        event_marker = "🟢" if event["direction"] == "BUY" else "🔴"
        lines.append(
            f"{index}. {event_marker} {event['symbol']} | "
            f"روزانه: {_format_percent(event.get('change24h'))} | "
            f"ساعتی: {_format_percent(event.get('change1h'))} | "
            f"کندل شکست: {_format_utc(event['candle_time'])}"
        )
        lines.append(
            f"   ریت تکنیکال: {_format_smc_rating_circles((ratings_by_symbol or {}).get(event['symbol']))}"
        )

    if not altcoin_events:
        lines.append("در سه کندل اخیر، ارز دیگری با شکست هم‌جهت BTC پیدا نشد.")

    lines.extend([
        "",
        "فهرست شامل تمام نمادهای واجد شرایط است؛ تعداد محدودیتی ندارد.",
        "فقط BTC مجوز ارسال گزارش و شروع کول‌داون ۶۰ دقیقه‌ای را دارد.",
    ])
    return "\n".join(lines).strip()



RATINGS_TIMEFRAMES = ("5m", "15m", "30m", "1h", "4h", "1d")


def _format_smc_rating(result: Optional[dict]) -> str:
    """Format one informational Technical Rating; never used as a filter."""
    if not result:
        return "ناموجود"
    rating = str(result.get("all_rating", "UNAVAILABLE")).upper()
    labels = {
        "STRONG_BUY": "🟢 خرید قوی",
        "BUY": "🟢 خرید",
        "NEUTRAL": "⚪ خنثی",
        "SELL": "🔴 فروش",
        "STRONG_SELL": "🔴 فروش قوی",
    }
    label = labels.get(rating, "ناموجود")
    score = result.get("overall_score")
    try:
        return f"{label} ({float(score):+.3f})" if score is not None else label
    except (TypeError, ValueError):
        return label


def _format_smc_rating_circles(results: Optional[dict]) -> str:
    """Return the six compact, color-coded All-rating circles for one symbol."""
    circles = []
    for timeframe in RATINGS_TIMEFRAMES:
        result = (results or {}).get(timeframe)
        rating = str((result or {}).get("all_rating", "UNAVAILABLE")).upper()
        circle = (
            "🟢" if rating in ("BUY", "STRONG_BUY")
            else "🔴" if rating in ("SELL", "STRONG_SELL")
            else "⚪" if rating == "NEUTRAL"
            else "⚫"
        )
        circles.append(f"{timeframe}:{circle}")
    return "  ".join(circles)


def _build_smc_technical_ratings(symbols: list[str]) -> dict[str, dict]:
    """Calculate display-only six-timeframe ratings for each reported symbol."""
    ordered_symbols = list(dict.fromkeys(symbol for symbol in symbols if symbol))
    results: dict[str, dict] = {symbol: {} for symbol in ordered_symbols}

    def calculate_one(symbol: str, timeframe: str):
        candles = get_rating_candles(symbol, timeframe)
        return calculate_technical_ratings(candles)

    tasks = [
        (symbol, timeframe)
        for symbol in ordered_symbols
        for timeframe in RATINGS_TIMEFRAMES
    ]
    with ThreadPoolExecutor(
        max_workers=min(8, max(1, len(tasks))),
        thread_name_prefix="scanner1-smc-ratings",
    ) as executor:
        futures = {
            executor.submit(calculate_one, symbol, timeframe): (symbol, timeframe)
            for symbol, timeframe in tasks
        }
        for future in as_completed(futures):
            symbol, timeframe = futures[future]
            try:
                results[symbol][timeframe] = future.result()
            except Exception as exc:
                LOG.warning(
                    "%s informational Technical Rating unavailable for %s: %s",
                    symbol, timeframe, exc,
                )
                results[symbol][timeframe] = None
    return results


def _attach_market_changes(events: list[dict]) -> None:
    """Attach Kraken 24h ticker change and closed-candle 1h change."""
    ticker_changes = {}
    try:
        for ticker in get_all_tickers():
            symbol = str(ticker.get("symbol", "")).upper()
            raw_change = ticker.get("change24h")
            if not symbol or raw_change is None:
                continue
            try:
                value = float(raw_change)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                ticker_changes[symbol] = value
    except Exception:
        LOG.exception("Could not retrieve Kraken ticker changes for SMC report")

    def one_hour_change(symbol: str) -> Optional[float]:
        try:
            candles = get_candles(
                symbol=symbol,
                timeframe="5m",
                limit=13,
                closed_only=True,
            )
            if len(candles) < 13:
                return None
            previous = float(candles[-13]["close"])
            current = float(candles[-1]["close"])
            if not math.isfinite(previous) or not math.isfinite(current) or previous == 0:
                return None
            return (current - previous) / previous * 100.0
        except Exception:
            LOG.exception("Could not calculate 1h change for %s", symbol)
            return None

    for event in events:
        event["change24h"] = ticker_changes.get(event["symbol"])
    with ThreadPoolExecutor(
        max_workers=SMC_SCAN_WORKERS,
        thread_name_prefix="scanner1-smc-change",
    ) as executor:
        futures = {
            executor.submit(one_hour_change, event["symbol"]): event
            for event in events
        }
        for future in as_completed(futures):
            futures[future]["change1h"] = future.result()


def _sort_breakout_events(events: list[dict], direction: str) -> None:
    """Sort BUY by strongest daily gain and SELL by deepest daily loss."""
    is_sell = str(direction).upper() == "SELL"
    events.sort(
        key=lambda item: (
            item.get("change24h") is None,
            (
                item.get("change24h", 0.0)
                if is_sell
                else -item.get("change24h", 0.0)
            ) if item.get("change24h") is not None else 0.0,
            item["symbol"],
        )
    )


def _run_btc_smc_breakout_engine(
    state: dict,
    save_state: Callable[[dict], None],
    state_lock,
) -> bool:
    """
    BTC is the sole SMC alert trigger and must break on the latest closed 30m
    candle. Once triggered, every other tradeable perpetual is checked for a
    first post-creation breakout in any of its latest three closed 30m candles.
    Only events matching BTC direction enter the unbounded daily-change-sorted
    list. BTC plus the first five listed altcoins receive charts.
    The 60-minute cooldown belongs to BTC only.
    """
    now_ms = int(time.time() * 1000)
    smc_state = state.setdefault("smc", {})
    cooldowns = smc_state.setdefault("cooldown_until", {})
    last_alerted = smc_state.setdefault("last_alerted_event", {})

    btc_cooldown_until = int(cooldowns.get(BTC_SYMBOL, 0) or 0)
    if btc_cooldown_until > now_ms:
        LOG.info(
            "SMC BTC trigger is in cooldown for %d more seconds",
            max(0, (btc_cooldown_until - now_ms) // 1000),
        )
        return

    # BTC is always evaluated first and is the only report authorization.
    try:
        btc_event = _scan_symbol(BTC_SYMBOL)
    except Exception as exc:
        LOG.warning("SMC BTC trigger scan failed: %s", exc)
        return

    if not btc_event:
        LOG.info("SMC BTC trigger not met; altcoin scan and report suppressed")
        return False

    if last_alerted.get(BTC_SYMBOL) == btc_event["event_id"]:
        LOG.info("SMC BTC breakout event was already reported; suppressing duplicate")
        return False

    # Only after BTC has triggered do we discover and scan other contracts.
    try:
        symbols = get_all_tradeable_symbols()
    except Exception:
        LOG.exception("Could not retrieve tradeable symbols after BTC SMC trigger")
        symbols = []

    altcoin_symbols = [
        symbol for symbol in symbols
        if symbol and symbol != BTC_SYMBOL
    ]

    LOG.info(
        "BTC SMC trigger confirmed (%s); scanning %d other Futures symbols",
        btc_event["direction"],
        len(altcoin_symbols),
    )

    events = [btc_event]
    failures = 0

    if altcoin_symbols:
        with ThreadPoolExecutor(
            max_workers=SMC_SCAN_WORKERS,
            thread_name_prefix="scanner1-smc",
        ) as executor:
            futures = {
                executor.submit(
                    _scan_symbol,
                    symbol,
                    btc_event["direction"],
                    3,
                ): symbol
                for symbol in altcoin_symbols
            }

            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    event = future.result()
                    if event:
                        # Only same-direction breakouts in the latest three
                        # closed candles enrich the BTC-authorized report.
                        events.append(event)
                except Exception as exc:
                    failures += 1
                    LOG.warning(
                        "SMC post-BTC scan skipped %s: %s",
                        symbol,
                        exc,
                    )

    altcoin_events = events[1:]
    _attach_market_changes(events)

    _sort_breakout_events(altcoin_events, btc_event["direction"])

    LOG.info(
        "SMC post-BTC scan completed: BTC trigger confirmed; "
        "%d/%d altcoins checked; %d errors; %d same-direction breakouts "
        "within the latest three closed candles",
        len(altcoin_symbols) - failures,
        len(altcoin_symbols),
        failures,
        len(altcoin_events),
    )

    # BTC always receives a chart. Only the first five altcoins in the
    # daily-change-sorted list receive charts; the text list is unbounded.
    chart_events = [btc_event, *altcoin_events[:5]]
    for event in chart_events:
        chart_candles = event.pop("_chart_candles", [])
        chart_boxes = event.pop("_chart_boxes", [])
        try:
            impulse_candles = get_candles(
                symbol=event["symbol"],
                timeframe=TF,
                limit=300,
                closed_only=True,
            )
            event["chart_path"] = _create_smc_50_candle_chart(
                symbol=event["symbol"],
                candles=chart_candles,
                boxes=chart_boxes,
                direction=event["direction"],
                impulse_candles=impulse_candles,
            )
        except Exception:
            LOG.exception(
                "Could not create 50-candle SMC chart for %s",
                event["symbol"],
            )
            event["chart_path"] = None

    # Keep Technical Ratings beside each matching symbol in the one SMC report.
    # Ratings are informational only and never gate or change breakout selection.
    ratings_symbols = [btc_event["symbol"], *[event["symbol"] for event in altcoin_events]]
    ratings_by_symbol = {}
    try:
        ratings_by_symbol = _build_smc_technical_ratings(ratings_symbols)
    except Exception:
        LOG.exception("Could not build informational Technical Ratings")
    message = _build_alert_message(
        btc_event,
        altcoin_events,
        ratings_by_symbol=ratings_by_symbol,
    )

    image_items = [
        {
            "symbol": event["symbol"],
            "path": event.get("chart_path"),
            "caption": (
                f"{'🟢' if event['direction'] == 'BUY' else '🔴'} "
                f"{event['direction']} | {event['symbol']} | "
                "SMC OB | 30m | 50 candles | Impulse MACD + RSI + Volume"
            ),
        }
        for event in chart_events
        if event.get("chart_path") and os.path.isfile(event["chart_path"])
    ]

    try:
        # The BTC event alone guarantees this report is sent, even when no
        # altcoin has a simultaneous breakout or an altcoin scan fails.
        send_message(message)
        if image_items:
            send_ordered_images(image_items)
    finally:
        for item in image_items:
            path = item.get("path")
            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    LOG.warning(
                        "Could not remove temporary SMC chart: %s",
                        path,
                    )

    # Only BTC owns the SMC trigger state and 60-minute cooldown.
    delivered_at = int(time.time() * 1000)
    with state_lock:
        smc_state = state.setdefault("smc", {})
        cooldowns = smc_state.setdefault("cooldown_until", {})
        last_alerted = smc_state.setdefault("last_alerted_event", {})
        cooldowns[BTC_SYMBOL] = (
            delivered_at + SMC_ALERT_COOLDOWN_MS
        )
        last_alerted[BTC_SYMBOL] = btc_event["event_id"]
        smc_state["last_reported_direction"] = btc_event["direction"]
        save_state(state)

    LOG.info(
        "BTC-authorized SMC report delivered with %d same-direction altcoin "
        "events in the latest three closed candles; BTC 60-minute cooldown started",
        len(altcoin_events),
    )
    return True

def run_smc_breakout_engine(
    state: dict,
    save_state: Callable[[dict], None],
    state_lock,
) -> bool:
    """Run the BTC-triggered market SMC engine; return True only after report delivery."""
    try:
        return bool(_run_btc_smc_breakout_engine(state, save_state, state_lock))
    except Exception:
        LOG.exception("BTC SMC engine failed")
        return False


