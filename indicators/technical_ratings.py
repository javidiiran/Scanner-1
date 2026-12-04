"""
Scanner 1 - Internal Technical Ratings engine

26 components:
    15 Moving Average votes
    11 Oscillator votes

Input:
    Closed OHLCV candles only.

Output:
    MA rating
    Oscillator rating
    Overall rating
    Recommendation category

The scanner computes all 26 components locally from closed Kraken Futures OHLCV candles.
No TradingView endpoint or external ratings feed is used.
"""

from typing import Dict, Sequence

import numpy as np


# ============================================================
# Constants
# ============================================================

STRONG_SELL = -0.5
SELL = -0.1
BUY = 0.1
STRONG_BUY = 0.5


# ============================================================
# Input validation
# ============================================================

def _validate_candles(candles):
    if not candles:
        raise ValueError("Candles are empty")

    required = ("open", "high", "low", "close", "volume")

    data = {}

    for key in required:
        try:
            values = np.asarray(
                [float(c[key]) for c in candles],
                dtype=float,
            )
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid candle field: {key}")

        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values in {key}")

        data[key] = values

    lengths = {key: len(values) for key, values in data.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"OHLCV candle arrays have different lengths: {lengths}")

    if len(data["close"]) < 220:
        raise ValueError(
            f"At least 220 closed candles are required; received {len(data['close'])}"
        )

    if np.any(data["high"] < data["low"]):
        raise ValueError("Invalid candle high/low values")
    if np.any(data["high"] < np.maximum(data["open"], data["close"])):
        raise ValueError("Candle high is below open/close")
    if np.any(data["low"] > np.minimum(data["open"], data["close"])):
        raise ValueError("Candle low is above open/close")
    if np.any(data["volume"] < 0):
        raise ValueError("Negative volume detected")
    if np.any(data["close"] <= 0):
        raise ValueError("Non-positive close price detected")

    return data


# ============================================================
# Basic calculations
# ============================================================

def sma(values, period):
    values = np.asarray(values, dtype=float)

    result = np.full(len(values), np.nan)

    if len(values) < period:
        return result

    for i in range(period - 1, len(values)):
        result[i] = np.mean(
            values[i - period + 1:i + 1]
        )

    return result


def ema(values, period):
    values = np.asarray(values, dtype=float)

    result = np.full(len(values), np.nan)

    if len(values) < period:
        return result

    alpha = 2.0 / (period + 1.0)

    result[period - 1] = np.mean(values[:period])

    for i in range(period, len(values)):
        result[i] = (
            alpha * values[i]
            + (1.0 - alpha) * result[i - 1]
        )

    return result


def wilder_rma(values, period):
    """
    Wilder's RMA with correct first-valid-value seeding.

    NaN warm-up values are skipped; a seed is created only after
    a complete contiguous window of `period` valid observations.
    A later invalid observation resets the seed rather than allowing
    NaNs to contaminate the remainder of the series.
    """
    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError("Wilder RMA input must be one-dimensional")
    if period <= 0:
        raise ValueError("Wilder RMA period must be positive")

    result = np.full(len(values), np.nan, dtype=float)
    run_start = None
    previous = np.nan

    for i, value in enumerate(values):
        if not np.isfinite(value):
            run_start = None
            previous = np.nan
            continue

        if run_start is None:
            run_start = i

        if i - run_start + 1 < period:
            continue

        if i - run_start + 1 == period:
            previous = float(np.mean(values[run_start:i + 1]))
        else:
            previous = (
                previous * (period - 1) + float(value)
            ) / period

        result[i] = previous

    return result


def highest(values, period):
    values = np.asarray(values, dtype=float)

    result = np.full(len(values), np.nan)

    for i in range(period - 1, len(values)):
        result[i] = np.max(
            values[i - period + 1:i + 1]
        )

    return result


def lowest(values, period):
    values = np.asarray(values, dtype=float)

    result = np.full(len(values), np.nan)

    for i in range(period - 1, len(values)):
        result[i] = np.min(
            values[i - period + 1:i + 1]
        )

    return result


def rolling_mean(values, period):
    return sma(values, period)


def wma(values, period):
    """Weighted moving average; newest candle receives the highest weight."""
    values = np.asarray(values, dtype=float)
    result = np.full(len(values), np.nan, dtype=float)
    if len(values) < period:
        return result
    weights = np.arange(1, period + 1, dtype=float)
    denominator = float(np.sum(weights))
    for i in range(period - 1, len(values)):
        window = values[i - period + 1:i + 1]
        if np.all(np.isfinite(window)):
            result[i] = float(np.dot(window, weights) / denominator)
    return result


def safe_divide(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # All rating indicators are time series. Fail clearly rather than
    # allowing NumPy to raise an opaque broadcasting exception.
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(
            f"Technical Ratings array length mismatch: "
            f"numerator={a.shape}, denominator={b.shape}"
        )

    result = np.full(a.shape, np.nan, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b) & (b != 0.0)
    result[valid] = a[valid] / b[valid]
    return result


# ============================================================
# Momentum and oscillators
# ============================================================

def calculate_rsi(close, period=14):
    close = np.asarray(close, dtype=float)

    if close.ndim != 1 or len(close) < period + 1:
        raise ValueError(f"RSI({period}) requires at least {period + 1} closes")

    # The first RSI observation requires `period` actual price changes.
    # Do not count a synthetic zero change at candle index 0.
    delta = np.full(len(close), np.nan, dtype=float)
    delta[1:] = np.diff(close)

    gains = np.where(np.isfinite(delta), np.maximum(delta, 0.0), np.nan)
    losses = np.where(np.isfinite(delta), np.maximum(-delta, 0.0), np.nan)

    avg_gain = wilder_rma(gains, period)
    avg_loss = wilder_rma(losses, period)

    rs = safe_divide(avg_gain, avg_loss)
    result = 100.0 - (100.0 / (1.0 + rs))

    result[(avg_loss == 0) & (avg_gain > 0)] = 100.0
    result[(avg_loss == 0) & (avg_gain == 0)] = 50.0

    return result


def calculate_stochastic(high, low, close, period=14):
    lowest_low = lowest(low, period)
    highest_high = highest(high, period)

    raw_k = 100.0 * safe_divide(
        close - lowest_low,
        highest_high - lowest_low,
    )

    raw_k = np.where(
        np.isfinite(raw_k),
        raw_k,
        50.0,
    )

    k = sma(raw_k, 3)
    d = sma(k, 3)

    return k, d


def calculate_cci(high, low, close, period=20):
    typical = (high + low + close) / 3.0

    mean = sma(typical, period)

    deviation = np.full(len(close), np.nan)

    for i in range(period - 1, len(close)):
        window = typical[i - period + 1:i + 1]

        deviation[i] = np.mean(
            np.abs(window - np.mean(window))
        )

    return safe_divide(
        typical - mean,
        0.015 * deviation,
    )


def calculate_dmi(high, low, close, period=14):
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)

    if not (high.ndim == low.ndim == close.ndim == 1):
        raise ValueError("DMI inputs must be one-dimensional")
    if not (len(high) == len(low) == len(close)):
        raise ValueError("DMI OHLC arrays must have equal lengths")
    if len(close) < 2 * period + 1:
        raise ValueError(f"DMI/ADX({period}) requires at least {2 * period + 1} candles")

    # Directional movement and true range start with the second candle;
    # the first candle has no previous close and is not a valid DM sample.
    up_move = np.full(len(high), np.nan, dtype=float)
    down_move = np.full(len(low), np.nan, dtype=float)
    up_move[1:] = np.diff(high)
    down_move[1:] = -np.diff(low)

    plus_dm = np.full(len(high), np.nan, dtype=float)
    minus_dm = np.full(len(low), np.nan, dtype=float)
    plus_dm[1:] = np.where(
        (up_move[1:] > down_move[1:]) & (up_move[1:] > 0.0),
        up_move[1:],
        0.0,
    )
    minus_dm[1:] = np.where(
        (down_move[1:] > up_move[1:]) & (down_move[1:] > 0.0),
        down_move[1:],
        0.0,
    )

    true_range = np.full(len(close), np.nan, dtype=float)
    previous_close = close[:-1]
    true_range[1:] = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - previous_close),
            np.abs(low[1:] - previous_close),
        ),
    )

    atr = wilder_rma(true_range, period)
    smoothed_plus = wilder_rma(plus_dm, period)
    smoothed_minus = wilder_rma(minus_dm, period)

    plus_di = 100.0 * safe_divide(smoothed_plus, atr)
    minus_di = 100.0 * safe_divide(smoothed_minus, atr)

    dx = 100.0 * safe_divide(
        np.abs(plus_di - minus_di),
        plus_di + minus_di,
    )

    # Keep the NaN warm-up. Replacing it with zero incorrectly seeds ADX
    # before the first full sequence of valid DX observations.
    adx = wilder_rma(dx, period)

    return plus_di, minus_di, adx


def calculate_macd(close):
    fast = ema(close, 12)
    slow = ema(close, 26)

    macd_line = fast - slow
    signal_line = ema(macd_line[25:], 9)

    full_signal = np.full(len(close), np.nan)
    full_signal[25:] = signal_line

    return macd_line, full_signal


def calculate_awesome_oscillator(high, low):
    median = (high + low) / 2.0

    return sma(median, 5) - sma(median, 34)


def calculate_stoch_rsi(close):
    rsi = calculate_rsi(close, 14)

    rsi_low = lowest(rsi, 14)
    rsi_high = highest(rsi, 14)

    raw = 100.0 * safe_divide(
        rsi - rsi_low,
        rsi_high - rsi_low,
    )

    raw = np.where(
        np.isfinite(raw),
        raw,
        50.0,
    )

    k = sma(raw, 3)
    d = sma(k, 3)

    return k, d


def calculate_williams_r(high, low, close, period=14):
    highest_high = highest(high, period)
    lowest_low = lowest(low, period)

    return -100.0 * safe_divide(
        highest_high - close,
        highest_high - lowest_low,
    )


def calculate_ultimate_oscillator(
    high,
    low,
    close,
):
    previous_close = np.roll(close, 1)
    previous_close[0] = close[0]

    true_low = np.minimum(low, previous_close)

    buying_pressure = close - true_low

    true_range = (
        np.maximum(high, previous_close)
        - true_low
    )

    def average(period):
        bp = np.full(len(close), np.nan)
        tr = np.full(len(close), np.nan)

        for i in range(period - 1, len(close)):
            bp[i] = np.sum(
                buying_pressure[i - period + 1:i + 1]
            )
            tr[i] = np.sum(
                true_range[i - period + 1:i + 1]
            )

        return safe_divide(bp, tr)

    avg7 = average(7)
    avg14 = average(14)
    avg28 = average(28)

    return 100.0 * (
        4.0 * avg7
        + 2.0 * avg14
        + avg28
    ) / 7.0


# ============================================================
# Rating helpers
# ============================================================

def _value(value):
    if not np.isfinite(value):
        return 0.0
    return float(value)


def _direction(value, reference):
    if not np.isfinite(value) or not np.isfinite(reference):
        return 0

    if value > reference:
        return 1

    if value < reference:
        return -1

    return 0


def _last_two(values):
    if len(values) < 2:
        raise ValueError("Not enough indicator values")

    return _value(values[-1]), _value(values[-2])


def classify_rating(score):
    score = float(score)
    if not np.isfinite(score):
        return "NEUTRAL"

    if score < STRONG_SELL:
        return "STRONG_SELL"
    if score < SELL:
        return "SELL"
    if score <= BUY:
        return "NEUTRAL"
    if score <= STRONG_BUY:
        return "BUY"
    return "STRONG_BUY"


# ============================================================
# Moving Average ratings: 15 votes
# ============================================================

def calculate_ma_votes(data):
    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    votes = {}

    # Six SMA votes
    for period in (10, 20, 30, 50, 100, 200):
        ma = sma(close, period)

        votes[f"SMA_{period}"] = _direction(
            close[-1],
            ma[-1],
        )

    # Six EMA votes
    for period in (10, 20, 30, 50, 100, 200):
        ma = ema(close, period)

        votes[f"EMA_{period}"] = _direction(
            close[-1],
            ma[-1],
        )

    # Hull Moving Average (9): WMA(sqrt(9), 2*WMA(9/2)-WMA(9)).
    half = wma(close, 4)
    full = wma(close, 9)
    raw_hma = 2.0 * half - full
    hma = wma(raw_hma, 3)

    votes["HMA_9"] = _direction(
        close[-1],
        hma[-1],
    )

    # Volume Weighted Moving Average (20)
    weighted_price = sma(close * volume, 20)
    average_volume = sma(volume, 20)

    vwma = safe_divide(
        weighted_price,
        average_volume,
    )

    votes["VWMA_20"] = _direction(
        close[-1],
        vwma[-1],
    )

    # Ichimoku Cloud (9, 26, 52)
    conversion = (
        highest(high, 9)
        + lowest(low, 9)
    ) / 2.0

    base = (
        highest(high, 26)
        + lowest(low, 26)
    ) / 2.0

    span_a = (conversion + base) / 2.0

    span_b = (
        highest(high, 52)
        + lowest(low, 52)
    ) / 2.0

    # Trend-oriented Ichimoku vote: price and conversion/base alignment
    # must agree with the leading cloud direction.
    ichimoku_buy = (
        close[-1] > base[-1]
        and conversion[-1] > base[-1]
        and span_a[-1] > span_b[-1]
    )

    ichimoku_sell = (
        close[-1] < base[-1]
        and conversion[-1] < base[-1]
        and span_a[-1] < span_b[-1]
    )

    votes["ICHIMOKU"] = (
        1 if ichimoku_buy
        else -1 if ichimoku_sell
        else 0
    )

    if len(votes) != 15:
        raise RuntimeError("MA vote count must equal 15")

    return votes


# ============================================================
# Oscillator ratings: 11 votes
# ============================================================

def calculate_oscillator_votes(data):
    close = data["close"]
    high = data["high"]
    low = data["low"]

    votes = {}

    # 1. RSI (14)
    rsi = calculate_rsi(close, 14)

    rsi_now, rsi_prev = _last_two(rsi)

    votes["RSI_14"] = (
        1 if rsi_now < 30 and rsi_now > rsi_prev
        else -1 if rsi_now > 70 and rsi_now < rsi_prev
        else 0
    )

    # 2. Stochastic (14, 3, 3)
    stoch_k, stoch_d = calculate_stochastic(
        high,
        low,
        close,
    )

    votes["STOCHASTIC"] = (
        1 if (
            stoch_k[-1] < 20
            and stoch_d[-1] < 20
            and stoch_k[-1] > stoch_d[-1]
        )
        else -1 if (
            stoch_k[-1] > 80
            and stoch_d[-1] > 80
            and stoch_k[-1] < stoch_d[-1]
        )
        else 0
    )

    # 3. CCI (20)
    cci = calculate_cci(high, low, close, 20)

    cci_now, cci_prev = _last_two(cci)

    votes["CCI_20"] = (
        1 if cci_now < -100 and cci_now > cci_prev
        else -1 if cci_now > 100 and cci_now < cci_prev
        else 0
    )

    # 4. ADX / DMI (14, 14)
    plus_di, minus_di, adx = calculate_dmi(
        high,
        low,
        close,
        14,
    )

    adx_now = _value(adx[-1])

    # ADX measures trend strength; +DI/-DI determine its direction.
    # Requiring ADX to rise for BUY but fall for SELL was asymmetric
    # and incorrectly suppressed valid bearish ratings.
    votes["ADX_14"] = (
        1 if plus_di[-1] > minus_di[-1] and adx_now > 20.0
        else -1 if minus_di[-1] > plus_di[-1] and adx_now > 20.0
        else 0
    )

    # 5. Awesome Oscillator
    ao = calculate_awesome_oscillator(high, low)

    ao_now = _value(ao[-1])
    ao_prev = _value(ao[-2])
    ao_prev2 = _value(ao[-3])

    votes["AO"] = (
        1 if (
            (ao_prev <= 0 and ao_now > 0)
            or (
                ao_now > 0
                and ao_prev > 0
                and ao_now > ao_prev
                and ao_prev < ao_prev2
            )
        )
        else -1 if (
            (ao_prev >= 0 and ao_now < 0)
            or (
                ao_now < 0
                and ao_prev < 0
                and ao_now < ao_prev
                and ao_prev > ao_prev2
            )
        )
        else 0
    )

    # 6. Momentum (10)
    # Calculate the last two values explicitly. This avoids vector-slice
    # shape mismatches and makes the closed-candle comparison unambiguous.
    if len(close) < 12:
        raise ValueError("Not enough candles for Momentum(10)")
    momentum_now = float(close[-1] - close[-11])
    momentum_previous = float(close[-2] - close[-12])

    votes["MOMENTUM_10"] = _direction(
        momentum_now,
        momentum_previous,
    )

    # 7. MACD (12, 26, 9)
    macd_line, signal_line = calculate_macd(close)

    votes["MACD"] = _direction(
        macd_line[-1],
        signal_line[-1],
    )

    # 8. Stochastic RSI (3, 3, 14, 14)
    stoch_rsi_k, stoch_rsi_d = calculate_stoch_rsi(
        close
    )

    # Trend direction is determined by the 200-period SMA.
    trend = sma(close, 200)[-1]

    downtrend = close[-1] < trend
    uptrend = close[-1] > trend

    votes["STOCH_RSI"] = (
        1 if (
            downtrend
            and stoch_rsi_k[-1] < 20
            and stoch_rsi_d[-1] < 20
            and stoch_rsi_k[-1] > stoch_rsi_d[-1]
        )
        else -1 if (
            uptrend
            and stoch_rsi_k[-1] > 80
            and stoch_rsi_d[-1] > 80
            and stoch_rsi_k[-1] < stoch_rsi_d[-1]
        )
        else 0
    )

    # 9. Williams %R (14)
    williams = calculate_williams_r(
        high,
        low,
        close,
        14,
    )

    wr_now, wr_prev = _last_two(williams)

    votes["WILLIAMS_R"] = (
        1 if wr_now < -80 and wr_now > wr_prev
        else -1 if wr_now > -20 and wr_now < wr_prev
        else 0
    )

    # 10. Bull Bear Power (13)
    ema13 = ema(close, 13)

    bull_power = high - ema13
    bear_power = low - ema13

    bull_now, bull_prev = _last_two(bull_power)
    bear_now, bear_prev = _last_two(bear_power)

    votes["BULL_BEAR_POWER"] = (
        1 if (
            close[-1] > ema13[-1]
            and bear_now < 0
            and bear_now > bear_prev
        )
        else -1 if (
            close[-1] < ema13[-1]
            and bull_now > 0
            and bull_now < bull_prev
        )
        else 0
    )

    # 11. Ultimate Oscillator (7, 14, 28)
    uo = calculate_ultimate_oscillator(
        high,
        low,
        close,
    )

    # The Ultimate Oscillator is contrarian at its extremes:
    # oversold (<30) is bullish; overbought (>70) is bearish.
    votes["ULTIMATE_OSCILLATOR"] = (
        1 if uo[-1] < 30
        else -1 if uo[-1] > 70
        else 0
    )

    if len(votes) != 11:
        raise RuntimeError(
            "Oscillator vote count must equal 11"
        )

    return votes


# ============================================================
# Public API
# ============================================================

def calculate_technical_ratings(
    candles: Sequence[Dict],
) -> Dict:
    """
    Calculate Technical Ratings for one symbol/timeframe.

    candles must contain CLOSED candles only.

    Each candle:
        {
            "open": float,
            "high": float,
            "low": float,
            "close": float,
            "volume": float
        }
    """

    data = _validate_candles(candles)

    ma_votes = calculate_ma_votes(data)

    oscillator_votes = calculate_oscillator_votes(data)

    ma_score = float(
        np.mean(list(ma_votes.values()))
    )

    oscillator_score = float(
        np.mean(list(oscillator_votes.values()))
    )

    # Scanner 1 All rating: equal-weight average of the two independently
    # calculated local summaries (MA and Oscillator). No external rating feed.
    overall_score = (
        ma_score + oscillator_score
    ) / 2.0

    return {
        "ma_score": ma_score,
        "oscillator_score": oscillator_score,
        "overall_score": overall_score,

        "ma_rating": classify_rating(ma_score),
        "oscillator_rating": classify_rating(
            oscillator_score
        ),
        "all_rating": classify_rating(overall_score),

        "ma_votes": ma_votes,
        "oscillator_votes": oscillator_votes,

        "ma_vote_count": len(ma_votes),
        "oscillator_vote_count": len(
            oscillator_votes
        ),
        "total_vote_count": (
            len(ma_votes) + len(oscillator_votes)
        ),
    }


def get_direction(rating: str):
    """
    Convert rating category to directional group.
    """

    if rating in ("BUY", "STRONG_BUY"):
        return "BUY"

    if rating in ("SELL", "STRONG_SELL"):
        return "SELL"

    return "NEUTRAL"
