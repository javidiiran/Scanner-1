
"""
Scanner 1 - MACD Chart Generator

Creates 30-minute candlestick charts with:
- 50 latest closed candles
- MACD line
- Signal line
- MACD histogram

Images are saved as PNG files for Telegram.
"""

import logging
import os
import tempfile
from datetime import datetime, timezone
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from indicators.macd import calculate_macd


logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

CHART_CANDLES = 50

FIGURE_SIZE = (14, 9)
DPI = 150

UP_COLOR = "#16a34a"
DOWN_COLOR = "#dc2626"
MACD_COLOR = "#2563eb"
SIGNAL_COLOR = "#f59e0b"


# ============================================================
# Validation
# ============================================================

def _validate_candles(candles: List[Dict]) -> List[Dict]:
    if not candles:
        raise ValueError("No candles supplied")

    normalized = []

    for candle in candles:
        try:
            item = {
                "time": int(candle["time"]),
                "open": float(candle["open"]),
                "high": float(candle["high"]),
                "low": float(candle["low"]),
                "close": float(candle["close"]),
                "volume": float(candle.get("volume", 0)),
            }

        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid candle: {candle}"
            ) from exc

        values = [
            item["open"],
            item["high"],
            item["low"],
            item["close"],
            item["volume"],
        ]

        if not all(np.isfinite(v) for v in values):
            raise ValueError(
                "Candle contains non-finite values"
            )

        if item["high"] < item["low"]:
            raise ValueError(
                "Candle high is below candle low"
            )

        normalized.append(item)

    normalized.sort(
        key=lambda item: item["time"]
    )

    # Remove duplicate timestamps.
    unique = {}

    for candle in normalized:
        unique[candle["time"]] = candle

    return list(unique.values())


def _format_price(value: float) -> str:
    if value >= 1000:
        return f"{value:,.2f}"

    if value >= 1:
        return f"{value:.4f}"

    if value >= 0.01:
        return f"{value:.6f}"

    return f"{value:.8f}"


# ============================================================
# Timestamp conversion
# ============================================================

def _convert_timestamps(candles: List[Dict]):
    """
    Kraken chart timestamps are normalized to milliseconds.
    """

    result = []

    for candle in candles:
        timestamp = candle["time"]

        if timestamp < 10_000_000_000:
            timestamp *= 1000

        dt = datetime.fromtimestamp(
            timestamp / 1000,
            tz=timezone.utc,
        )

        result.append(dt)

    return result


# ============================================================
# MACD calculation
# ============================================================

def _calculate_chart_indicators(candles):
    closes = np.asarray(
        [c["close"] for c in candles],
        dtype=float,
    )

    macd, signal, histogram = calculate_macd(
        closes,
        fast=12,
        slow=26,
        signal_period=9,
    )

    return macd, signal, histogram


# ============================================================
# Candlestick chart
# ============================================================

def _draw_candlesticks(ax, candles, dates):
    x_values = mdates.date2num(dates)

    if len(x_values) > 1:
        spacing = float(
            np.median(np.diff(x_values))
        )
    else:
        spacing = 30 / (24 * 60)

    candle_width = spacing * 0.68

    for candle, x in zip(candles, x_values):
        open_price = candle["open"]
        high_price = candle["high"]
        low_price = candle["low"]
        close_price = candle["close"]

        bullish = close_price >= open_price

        color = (
            UP_COLOR if bullish
            else DOWN_COLOR
        )

        # High-low wick.
        ax.plot(
            [x, x],
            [low_price, high_price],
            color=color,
            linewidth=1.0,
            zorder=2,
        )

        # Candle body.
        body_bottom = min(
            open_price,
            close_price,
        )

        body_height = abs(
            close_price - open_price
        )

        # Keep doji candles visible.
        minimum_height = max(
            abs(close_price) * 0.00001,
            1e-12,
        )

        if body_height < minimum_height:
            body_height = minimum_height

        rectangle = patches.Rectangle(
            (
                x - candle_width / 2,
                body_bottom,
            ),
            candle_width,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            alpha=0.9,
            zorder=3,
        )

        ax.add_patch(rectangle)

    ax.set_xlim(
        x_values[0] - spacing,
        x_values[-1] + spacing,
    )

    ax.xaxis_date()
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%m-%d %H:%M",
            tz=timezone.utc,
        )
    )

    ax.grid(
        True,
        alpha=0.22,
        linestyle="--",
    )

    ax.set_ylabel("Price (USD)")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda value, _: _format_price(value)
        )
    )


# ============================================================
# MACD panel
# ============================================================

def _draw_macd_panel(
    ax,
    dates,
    macd,
    signal,
    histogram,
):
    x_values = mdates.date2num(dates)

    hist_colors = [
        UP_COLOR if value >= 0 else DOWN_COLOR
        for value in histogram
    ]

    ax.bar(
        x_values,
        histogram,
        width=0.68 * (
            np.median(np.diff(x_values))
            if len(x_values) > 1
            else 30 / 1440
        ),
        color=hist_colors,
        alpha=0.45,
        label="Histogram",
        zorder=1,
    )

    ax.plot(
        x_values,
        macd,
        color=MACD_COLOR,
        linewidth=1.6,
        label="MACD",
        zorder=3,
    )

    ax.plot(
        x_values,
        signal,
        color=SIGNAL_COLOR,
        linewidth=1.5,
        label="Signal",
        zorder=3,
    )

    ax.axhline(
        0,
        color="gray",
        linewidth=0.8,
        alpha=0.8,
    )

    ax.grid(
        True,
        alpha=0.22,
        linestyle="--",
    )

    ax.set_ylabel("MACD")
    ax.set_xlabel("UTC Time")

    ax.legend(
        loc="upper left",
        fontsize=8,
        ncol=3,
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%m-%d %H:%M",
            tz=timezone.utc,
        )
    )


# ============================================================
# Main chart function
# ============================================================

def create_macd_chart(
    symbol: str,
    candles: List[Dict],
    direction: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> str:
    """
    Create a 30-minute candlestick + MACD chart.

    Parameters
    ----------
    symbol:
        Kraken Futures symbol.

    candles:
        Closed OHLCV candles.

    direction:
        Optional BUY or SELL label.

    output_dir:
        Directory for PNG output.

    Returns
    -------
    str:
        Absolute path to generated PNG.
    """

    normalized = _validate_candles(candles)

    if len(normalized) < 40:
        raise ValueError(
            f"At least 40 candles required for chart: {symbol}"
        )

    # Calculate indicators before trimming the chart.
    macd, signal, histogram = (
        _calculate_chart_indicators(normalized)
    )

    # Display only the latest 50 closed candles.
    normalized = normalized[-CHART_CANDLES:]

    macd = macd[-CHART_CANDLES:]
    signal = signal[-CHART_CANDLES:]
    histogram = histogram[-CHART_CANDLES:]

    if not (
        np.all(np.isfinite(macd))
        and np.all(np.isfinite(signal))
        and np.all(np.isfinite(histogram))
    ):
        raise ValueError(
            f"MACD contains invalid values for {symbol}"
        )

    dates = _convert_timestamps(normalized)

    if direction:
        direction = direction.upper()

        if direction not in ("BUY", "SELL"):
            raise ValueError(
                "Direction must be BUY or SELL"
            )

    last_close = normalized[-1]["close"]

    title = (
        f"Scanner 1 | {symbol} | 30m"
    )

    if direction:
        marker = (
            "🟢 BUY"
            if direction == "BUY"
            else "🔴 SELL"
        )

        title += f" | {marker}"

    fig, (price_ax, macd_ax) = plt.subplots(
        2,
        1,
        figsize=FIGURE_SIZE,
        dpi=DPI,
        sharex=True,
        gridspec_kw={
            "height_ratios": [3, 1.4],
        },
    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    _draw_candlesticks(
        price_ax,
        normalized,
        dates,
    )

    _draw_macd_panel(
        macd_ax,
        dates,
        macd,
        signal,
        histogram,
    )

    price_ax.set_title(
        f"Last Close: {_format_price(last_close)} USD",
        fontsize=10,
        loc="left",
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    if output_dir is None:
        output_dir = tempfile.gettempdir()

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    safe_symbol = "".join(
        char if char.isalnum() or char in "_-"
        else "_"
        for char in symbol
    )

    timestamp = int(time_now())

    filename = (
        f"scanner1_{safe_symbol}_30m_{timestamp}.png"
    )

    output_path = os.path.abspath(
        os.path.join(
            output_dir,
            filename,
        )
    )

    try:
        fig.savefig(
            output_path,
            format="png",
            dpi=DPI,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    logger.info(
        "MACD chart created: %s",
        output_path,
    )

    return output_path


def time_now() -> int:
    """
    Current Unix timestamp.
    """

    import time

    return int(time.time())


# ============================================================
# Report chart helper
# ============================================================

def create_macd_report_charts(
    symbols: List[str],
    candles_by_symbol: Dict[str, List[Dict]],
    direction: str,
    output_dir: Optional[str] = None,
) -> List[Dict]:
    """
    Create charts in the exact supplied symbol order.

    Expected order from scanner:
        1. BTC
        2. XAUT
        3-12. Ten ranked futures symbols

    Returns:
        [
            {
                "symbol": "...",
                "path": "...",
                "caption": "..."
            }
        ]

    Missing symbols raise an error instead of silently
    creating an incomplete 12-chart report.
    """

    direction = direction.upper()

    if direction not in ("BUY", "SELL"):
        raise ValueError(
            "Direction must be BUY or SELL"
        )

    if len(symbols) != 12:
        raise ValueError(
            f"MACD report requires exactly 12 symbols; "
            f"received {len(symbols)}"
        )

    if len(set(symbols)) != 12:
        raise ValueError(
            "MACD report symbols must be unique"
        )

    images = []

    for index, symbol in enumerate(symbols):
        if symbol not in candles_by_symbol:
            raise LookupError(
                f"Missing candle data for {symbol}"
            )

        path = create_macd_chart(
            symbol=symbol,
            candles=candles_by_symbol[symbol],
            direction=direction,
            output_dir=output_dir,
        )

        caption = (
            f"{'🟢' if direction == 'BUY' else '🔴'} "
            f"{direction} | {symbol} | 30m"
        )

        images.append({
            "symbol": symbol,
            "path": path,
            "caption": caption,
        })

    return images
