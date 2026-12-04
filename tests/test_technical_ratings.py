import math

import numpy as np
import pytest

from indicators.technical_ratings import (
    calculate_technical_ratings,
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
