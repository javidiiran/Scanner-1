
"""
Scanner 1 - MACD Indicators

Standard MACD functions are preserved.
Impulse MACD follows the LazyBear formula.

Closed candles only.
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
    """Calculate standard MACD line, signal line and histogram."""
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
    """
    Detect the latest confirmed standard MACD crossover.

    Input must contain CLOSED candles only.
    """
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
# IMPULSE MACD - LAZYBEAR
# ============================================================

def smma(
    values: Sequence[float],
    period: int,
) -> np.ndarray:
    """Calculate Smoothed Moving Average (SMMA/RMA)."""
    data = np.asarray(values, dtype=float)

    if period <= 0:
        raise ValueError("SMMA period must be positive")

    if data.ndim != 1:
        raise ValueError("SMMA input must be one-dimensional")

    if not np.all(np.isfinite(data)):
        raise ValueError("SMMA input contains invalid values")

    if len(data) < period:
        raise ValueError(f"Not enough values for SMMA({period})")

    result = np.full(len(data), np.nan, dtype=float)

    result[period - 1] = np.mean(data[:period])

    for index in range(period, len(data)):
        result[index] = (
            result[index - 1] * (period - 1) + data[index]
        ) / period

    return result


def sma(
    values: Sequence[float],
    period: int,
) -> np.ndarray:
    """Calculate Simple Moving Average."""
    data = np.asarray(values, dtype=float)

    if period <= 0:
        raise ValueError("SMA period must be positive")

    if data.ndim != 1:
        raise ValueError("SMA input must be one-dimensional")

    if not np.all(np.isfinite(data)):
        raise ValueError("SMA input contains invalid values")

    if len(data) < period:
        raise ValueError(f"Not enough values for SMA({period})")

    result = np.full(len(data), np.nan, dtype=float)

    cumulative = np.cumsum(
        np.insert(data, 0, 0.0)
    )

    result[period - 1:] = (
        cumulative[period:] - cumulative[:-period]
    ) / period

    return result


def calculate_impulse_macd(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    length_ma: int = 34,
    length_signal: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate LazyBear Impulse MACD.

    Formula:

        src = (high + low + close) / 3

        hi = SMMA(high, lengthMA)
        lo = SMMA(low, lengthMA)
        mi = EMA(src, lengthMA)

        md = mi > hi ? mi - hi :
             mi < lo ? mi - lo : 0

        signal = SMA(md, lengthSignal)
        histogram = md - signal
    """
    high = np.asarray(highs, dtype=float)
    low = np.asarray(lows, dtype=float)
    close = np.asarray(closes, dtype=float)

    if not (
        len(high) == len(low) == len(close)
    ):
        raise ValueError(
            "High, low and close arrays must have equal lengths"
        )

    if high.ndim != 1:
        raise ValueError("OHLC arrays must be one-dimensional")

    if not (
        np.all(np.isfinite(high))
        and np.all(np.isfinite(low))
        and np.all(np.isfinite(close))
    ):
        raise ValueError("OHLC data contains invalid values")

    if np.any(high < low):
        raise ValueError("Invalid OHLC data: high is below low")

    if length_ma <= 0 or length_signal <= 0:
        raise ValueError("Impulse MACD periods must be positive")

    minimum = length_ma + length_signal

    if len(close) < minimum:
        raise ValueError(
            f"Need at least {minimum} closed candles"
        )

    source = (high + low + close) / 3.0

    high_smma = smma(high, length_ma)
    low_smma = smma(low, length_ma)
    source_ema = ema(source, length_ma)

    md = np.zeros(len(close), dtype=float)

    valid_start = length_ma - 1

    for index in range(valid_start, len(close)):
        if source_ema[index] > high_smma[index]:
            md[index] = (
                source_ema[index] - high_smma[index]
            )
        elif source_ema[index] < low_smma[index]:
            md[index] = (
                source_ema[index] - low_smma[index]
            )
        else:
            md[index] = 0.0

    valid_md = md[valid_start:]

    signal_valid = sma(
        valid_md,
        length_signal,
    )

    signal_line = np.full(len(close), np.nan)

    signal_start = valid_start + length_signal - 1

    signal_line[signal_start:] = signal_valid[
        length_signal - 1:
    ]

    histogram = md - signal_line

    return md, signal_line, histogram


def detect_impulse_macd_crossover(
    candles: Sequence[dict],
    candle_timestamps: Sequence[int],
    length_ma: int = 34,
    length_signal: int = 9,
) -> Optional[MACDResult]:
    """
    Detect a NEW confirmed Impulse MACD crossover.

    Only the latest two CLOSED candles are evaluated.

    BUY:
        Previous MD < previous Signal
        Current MD > current Signal

    SELL:
        Previous MD > previous Signal
        Current MD < current Signal

    Zero values, equality, touching, and unchanged lines
    are not accepted as a crossover.
    """
    timestamps = np.asarray(candle_timestamps)

    if len(candles) != len(timestamps):
        raise ValueError(
            "Candles and timestamps must have equal lengths"
        )

    if len(candles) < length_ma + length_signal + 1:
        raise ValueError("Insufficient closed candles")

    try:
        highs = [float(candle["high"]) for candle in candles]
        lows = [float(candle["low"]) for candle in candles]
        closes = [float(candle["close"]) for candle in candles]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Candles must contain valid high, low and close fields"
        ) from exc

    md, signal_line, histogram = calculate_impulse_macd(
        highs=highs,
        lows=lows,
        closes=closes,
        length_ma=length_ma,
        length_signal=length_signal,
    )

    current_md = float(md[-1])
    current_signal = float(signal_line[-1])

    previous_md = float(md[-2])
    previous_signal = float(signal_line[-2])

    current_histogram = float(histogram[-1])
    previous_histogram = float(histogram[-2])

    values = (
        current_md,
        current_signal,
        previous_md,
        previous_signal,
        current_histogram,
        previous_histogram,
    )

    if not all(np.isfinite(value) for value in values):
        return None

    # Zero MD or Signal is neutral and cannot confirm a signal.
    if (
        current_md == 0.0
        or current_signal == 0.0
        or previous_md == 0.0
        or previous_signal == 0.0
    ):
        return None

    previous_difference = previous_md - previous_signal
    current_difference = current_md - current_signal

    # Exact equality or touching is not a valid crossover.
    if previous_difference == 0.0 or current_difference == 0.0:
        return None

    # Reject unchanged/flat MD or Signal lines.
    if current_md == previous_md:
        return None

    if current_signal == previous_signal:
        return None

    direction = None

    bullish_cross = (
        previous_difference < 0.0
        and current_difference > 0.0
    )

    bearish_cross = (
        previous_difference > 0.0
        and current_difference < 0.0
    )

    if bullish_cross:
        direction = "BUY"

    elif bearish_cross:
        direction = "SELL"

    if direction is None:
        return None

    return MACDResult(
        macd=current_md,
        signal=current_signal,
        histogram=current_histogram,
        previous_macd=previous_md,
        previous_signal=previous_signal,
        previous_histogram=previous_histogram,
        candle_timestamp=int(timestamps[-1]),
        direction=direction,
    )
