import numpy as np
import pytest

import indicators.macd as impulse


def make_candles(count=600):
    x = np.arange(count, dtype=float)
    close = 100.0 + 0.02 * x + 12.0 * np.sin(x / 11.0)
    candles = []
    for i, price in enumerate(close):
        candles.append({
            "time": i * 1_800_000,
            "open": float(price - 0.1),
            "high": float(price + 1.0),
            "low": float(price - 1.0),
            "close": float(price),
            "volume": 1000.0 + i,
        })
    return candles


def test_impulse_calculation_returns_consistent_full_length_series():
    candles = make_candles()
    md, signal, histogram = impulse.calculate_impulse_macd(
        [c["high"] for c in candles],
        [c["low"] for c in candles],
        [c["close"] for c in candles],
        length_ma=34,
        length_signal=9,
    )
    assert len(md) == len(signal) == len(histogram) == len(candles)
    assert np.all(np.isfinite(md))
    assert np.all(np.isfinite(signal[41:]))
    assert np.allclose(histogram[41:], md[41:] - signal[41:])


def test_detector_reports_only_a_real_closed_candle_cross():
    candles = make_candles()
    md, signal, _ = impulse.calculate_impulse_macd(
        [c["high"] for c in candles],
        [c["low"] for c in candles],
        [c["close"] for c in candles],
    )
    differences = md - signal
    crossing = None
    for i in range(1, len(candles)):
        if (
            md[i - 1] != 0.0
            and md[i] != 0.0
            and differences[i - 1] < 0.0 < differences[i]
        ):
            crossing = (i, "BUY")
            break
        if (
            md[i - 1] != 0.0
            and md[i] != 0.0
            and differences[i - 1] > 0.0 > differences[i]
        ):
            crossing = (i, "SELL")
            break

    assert crossing is not None, "synthetic history should contain a strict cross"
    index, expected_direction = crossing
    result = impulse.detect_impulse_macd_crossover(
        candles[:index + 1],
        [c["time"] for c in candles[:index + 1]],
    )
    assert result is not None
    assert result.direction == expected_direction
    assert result.candle_timestamp == candles[index]["time"]


def test_detector_rejects_duplicate_or_unsorted_timestamps():
    candles = make_candles(60)
    timestamps = [c["time"] for c in candles]
    timestamps[-1] = timestamps[-2]
    with pytest.raises(ValueError, match="strictly increasing"):
        impulse.detect_impulse_macd_crossover(candles, timestamps)


def test_neutral_md_cannot_trigger_a_cross(monkeypatch):
    candles = make_candles(60)
    md = np.ones(60, dtype=float)
    signal = np.ones(60, dtype=float)
    histogram = np.zeros(60, dtype=float)

    md[-2] = 0.0
    md[-1] = 1.0
    signal[-2] = 0.5
    signal[-1] = 0.5
    histogram[:] = md - signal

    monkeypatch.setattr(
        impulse,
        "calculate_impulse_macd",
        lambda **kwargs: (md, signal, histogram),
    )
    result = impulse.detect_impulse_macd_crossover(
        candles,
        [c["time"] for c in candles],
    )
    assert result is None
