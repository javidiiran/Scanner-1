
"""Scanner 1 - Standard MACD indicator utilities.

This module contains only the conventional MACD calculation and
crossover detector. Impulse MACD is not part of Scanner 1.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MACDResult:
    macd: float
    signal: float
    histogram: float
    previous_macd: float
    previous_signal: float
    previous_histogram: float
    candle_timestamp: int
    direction: Optional[str]


# ============================================================
# STANDARD MACD
# ============================================================

def ema(values: Sequence[float], period: int) -> np.ndarray:
    """Calculate Exponential Moving Average."""
    data = np.asarray(values, dtype=float)

    if period <= 0:
        raise ValueError("EMA period must be positive")

    if len(data) < period:
        raise ValueError(f"Not enough values for EMA({period})")

    result = np.full(len(data), np.nan, dtype=float)
    alpha = 2.0 / (period + 1.0)

    result[period - 1] = np.mean(data[:period])

    for index in range(period, len(data)):
        result[index] = (
            alpha * data[index]
            + (1.0 - alpha) * result[index - 1]
        )

    return result


def calculate_macd(
    closes: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    prices = np.asarray(closes, dtype=float)

    if prices.ndim != 1:
        raise ValueError("Close prices must be one-dimensional")

    if not np.all(np.isfinite(prices)):
        raise ValueError("Close prices contain invalid values")

    if fast <= 0 or slow <= 0 or signal_period <= 0:
        raise ValueError("MACD periods must be positive")

    if fast >= slow:
        raise ValueError("Fast EMA must be smaller than slow EMA")

    minimum = slow + signal_period - 1

    if len(prices) < minimum:
        raise ValueError(
            f"Need at least {minimum} closing prices"
        )

    fast_ema = ema(prices, fast)
    slow_ema = ema(prices, slow)

    macd_line = fast_ema - slow_ema

    valid_macd = macd_line[np.isfinite(macd_line)]

    signal_valid = ema(valid_macd, signal_period)

    signal_line = np.full(len(prices), np.nan)

    start = len(prices) - len(valid_macd)

    signal_line[start:] = signal_valid

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def detect_macd_crossover(
    closes: Sequence[float],
    candle_timestamps: Sequence[int],
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> Optional[MACDResult]:

    prices = np.asarray(closes, dtype=float)
    timestamps = np.asarray(candle_timestamps)

    if len(prices) != len(timestamps):
        raise ValueError(
            "Closes and timestamps must have equal lengths"
        )

    if len(prices) < slow + signal_period + 1:
        raise ValueError("Insufficient closed candles")

    macd_line, signal_line, histogram = calculate_macd(
        prices,
        fast=fast,
        slow=slow,
        signal_period=signal_period,
    )

    current_macd = float(macd_line[-1])
    current_signal = float(signal_line[-1])

    previous_macd = float(macd_line[-2])
    previous_signal = float(signal_line[-2])

    current_histogram = float(histogram[-1])
    previous_histogram = float(histogram[-2])

    direction = None

    bullish_cross = (
        previous_macd <= previous_signal
        and current_macd > current_signal
    )

    bearish_cross = (
        previous_macd >= previous_signal
        and current_macd < current_signal
    )

    if bullish_cross:
        direction = "BUY"

    elif bearish_cross:
        direction = "SELL"

    if direction is None:
        return None

    return MACDResult(
        macd=current_macd,
        signal=current_signal,
        histogram=current_histogram,
        previous_macd=previous_macd,
        previous_signal=previous_signal,
        previous_histogram=previous_histogram,
        candle_timestamp=int(timestamps[-1]),
        direction=direction,
    )


# ============================================================
