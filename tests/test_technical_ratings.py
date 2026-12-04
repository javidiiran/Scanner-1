import math

import numpy as np
import pytest

from config import (
    RATINGS_DISPLAY_TIMEFRAMES,
    RATINGS_TRIGGER_TIMEFRAMES,
)

from indicators.technical_ratings import (
    calculate_technical_ratings,
    calculate_dmi,
    calculate_rsi,
    calculate_ultimate_oscillator,
    safe_divide,
)


def make_candles(count=300):
    candles = []
    previous = 100.0
    for i in range(count):
        close = 100.0 + i * 0.035 + math.sin(i / 5.0) * 1.8
        open_price = previous
        high = max(open_price, close) + 0.7
        low = min(open_price, close) - 0.7
        candles.append({
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000.0 + (i % 17) * 25.0,
        })
        previous = close
    return candles


def test_internal_ratings_returns_all_26_votes():
    result = calculate_technical_ratings(make_candles(300))
    assert result["ma_vote_count"] == 15
    assert result["oscillator_vote_count"] == 11
    assert result["total_vote_count"] == 26
    assert set(result["ma_votes"].values()) <= {-1, 0, 1}
    assert set(result["oscillator_votes"].values()) <= {-1, 0, 1}
    assert math.isfinite(result["ma_score"])
    assert math.isfinite(result["oscillator_score"])
    assert math.isfinite(result["overall_score"])


def test_internal_ratings_accepts_exact_220_closed_candles():
    result = calculate_technical_ratings(make_candles(220))
    assert result["total_vote_count"] == 26


def test_safe_divide_reports_shape_mismatch_clearly():
    with pytest.raises(ValueError, match="array length mismatch"):
        safe_divide(np.ones(10), np.ones(290))


def test_rating_threshold_boundaries():
    from indicators.technical_ratings import classify_rating
    assert classify_rating(0.50001) == "STRONG_BUY"
    assert classify_rating(0.5) == "BUY"
    assert classify_rating(0.1) == "NEUTRAL"
    assert classify_rating(-0.1) == "NEUTRAL"
    assert classify_rating(-0.10001) == "SELL"
    assert classify_rating(-0.5) == "SELL"
    assert classify_rating(-0.50001) == "STRONG_SELL"


def test_rsi_uses_fourteen_real_price_changes_not_a_synthetic_zero():
    close = np.arange(100.0, 116.0)
    rsi = calculate_rsi(close, 14)
    assert math.isnan(rsi[13])
    assert rsi[14] == pytest.approx(100.0)


def test_rsi_flat_market_is_neutral():
    rsi = calculate_rsi(np.full(40, 100.0), 14)
    assert rsi[-1] == pytest.approx(50.0)


def test_dmi_and_adx_are_seeded_after_valid_directional_history():
    rising = np.arange(100.0, 180.0)
    high = rising + 1.0
    low = rising - 1.0
    plus_di, minus_di, adx = calculate_dmi(high, low, rising, 14)
    assert plus_di[-1] > minus_di[-1]
    assert adx[-1] > 20.0

    falling = rising[::-1]
    high = falling + 1.0
    low = falling - 1.0
    plus_di, minus_di, adx = calculate_dmi(high, low, falling, 14)
    assert minus_di[-1] > plus_di[-1]
    assert adx[-1] > 20.0


def test_ultimate_oscillator_extremes_are_contrarian():
    rising = np.arange(100.0, 180.0)
    high = rising + 0.1
    low = rising - 0.1
    uo = calculate_ultimate_oscillator(high, low, rising)
    assert uo[-1] > 70.0



def test_only_5m_15m_30m_gate_technical_ratings_reports():
    assert RATINGS_TRIGGER_TIMEFRAMES == ["5m", "15m", "30m"]
    assert all(
        timeframe in RATINGS_DISPLAY_TIMEFRAMES
        for timeframe in RATINGS_TRIGGER_TIMEFRAMES
    )
    # Higher timeframes remain available for display, not confirmation.
    assert "1h" in RATINGS_DISPLAY_TIMEFRAMES
    assert "4h" in RATINGS_DISPLAY_TIMEFRAMES
    assert "1d" in RATINGS_DISPLAY_TIMEFRAMES
    assert not any(
        timeframe in RATINGS_TRIGGER_TIMEFRAMES
        for timeframe in ("1h", "4h", "1d")
    )
