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




def test_first_four_timeframes_gate_technical_ratings_reports():
    assert RATINGS_TRIGGER_TIMEFRAMES == ["5m", "15m", "30m", "1h"]
    assert all(
        timeframe in RATINGS_DISPLAY_TIMEFRAMES
        for timeframe in RATINGS_TRIGGER_TIMEFRAMES
    )
    assert "4h" in RATINGS_DISPLAY_TIMEFRAMES
    assert "1d" in RATINGS_DISPLAY_TIMEFRAMES
    assert not any(
        timeframe in RATINGS_TRIGGER_TIMEFRAMES
        for timeframe in ("4h", "1d")
    )


def test_higher_timeframes_never_gate_btc_ratings_direction():
    from scanner import _get_btc_confirmed_direction

    ratings = {
        "5m": {"all_rating": "STRONG_BUY"},
        "15m": {"all_rating": "BUY"},
        "30m": {"all_rating": "STRONG_BUY"},
        "1h": {"all_rating": "BUY"},
        # Only the two display-only timeframes may disagree.
        "4h": {"all_rating": "STRONG_SELL"},
        "1d": {"all_rating": "SELL"},
    }
    assert _get_btc_confirmed_direction(ratings) == "BUY"


def test_all_four_primary_timeframes_must_agree():
    from scanner import _get_btc_confirmed_direction

    ratings = {
        "5m": {"all_rating": "BUY"},
        "15m": {"all_rating": "BUY"},
        "30m": {"all_rating": "BUY"},
        "1h": {"all_rating": "SELL"},
        "4h": {"all_rating": "BUY"},
        "1d": {"all_rating": "BUY"},
    }
    assert _get_btc_confirmed_direction(ratings) is None


def test_mismatch_report_once_then_report_when_alignment_returns(monkeypatch):
    import scanner

    symbols = [f"PF_TEST{i}USD" for i in range(10)]
    btc_ratings = {
        timeframe: {"all_rating": "BUY", "overall_score": 0.3}
        for timeframe in RATINGS_DISPLAY_TIMEFRAMES
    }
    sent_messages = []

    monkeypatch.setattr(scanner, "_get_btc_ratings", lambda: btc_ratings)
    monkeypatch.setattr(scanner, "_get_ranked_symbols", lambda direction, count: symbols)
    monkeypatch.setattr(scanner, "get_ticker_map", lambda: {scanner.XAUT_SYMBOL: {}})
    monkeypatch.setattr(
        scanner,
        "_get_symbol_ratings",
        lambda requested: (
            {symbol: {} for symbol in requested},
            {symbol: {} for symbol in requested},
        ),
    )
    monkeypatch.setattr(scanner, "build_ratings_report", lambda **kwargs: "TECHNICAL RATINGS BODY")
    monkeypatch.setattr(scanner, "send_message", sent_messages.append)
    monkeypatch.setattr(scanner, "_create_report_chart_images", lambda symbols, direction: [])
    monkeypatch.setattr(scanner, "send_manual_status_button", lambda: None)
    monkeypatch.setattr(scanner, "save_state", lambda state: None)

    state = scanner._default_state()

    # First alignment establishes a baseline silently.
    scanner.run_ratings_engine(state)
    assert state["ratings"]["last_reported_direction"] == "BUY"
    assert sent_messages == []

    # No report while the four primary timeframes remain BUY.
    scanner.run_ratings_engine(state)
    assert sent_messages == []

    # The first mismatch sends one gray notice immediately.
    for timeframe in ("5m", "15m", "30m"):
        btc_ratings[timeframe]["all_rating"] = "SELL"
    scanner.run_ratings_engine(state)
    assert len(sent_messages) == 1
    assert sent_messages[-1].startswith("⚪ ")
    assert sent_messages[-1].endswith("⚪ وضعیت چهار تایم‌فریم BTC: عدم هم‌جهتی")
    assert state["ratings"]["last_reported_consensus_state"] == "MIXED"

    # Continuing mismatch does not send repeated notices.
    scanner.run_ratings_engine(state)
    assert len(sent_messages) == 1

    # First new alignment after mismatch sends the full red ratings report.
    btc_ratings["1h"]["all_rating"] = "SELL"
    scanner.run_ratings_engine(state)
    assert len(sent_messages) == 2
    assert sent_messages[-1].startswith("🔴 ")
    assert "TECHNICAL RATINGS BODY" in sent_messages[-1]
    assert sent_messages[-1].endswith("🔴 وضعیت چهار تایم‌فریم BTC: هماهنگی نزولی")
    assert state["ratings"]["last_reported_direction"] == "SELL"

    # A stable alignment does not repeat; a full reversal still reports.
    scanner.run_ratings_engine(state)
    assert len(sent_messages) == 2
    for timeframe in ("5m", "15m", "30m", "1h"):
        btc_ratings[timeframe]["all_rating"] = "BUY"
    scanner.run_ratings_engine(state)
    assert len(sent_messages) == 3
    assert sent_messages[-1].startswith("🟢 ")
    assert sent_messages[-1].endswith("🟢 وضعیت چهار تایم‌فریم BTC: هماهنگی صعودی")
    assert state["ratings"]["last_reported_direction"] == "BUY"


def test_slow_engine_does_not_block_independent_engine_worker(monkeypatch):
    import threading
    import time
    import scanner

    monkeypatch.setattr(scanner, "RUNNING", True)
    monkeypatch.setattr(scanner, "SCAN_INTERVAL_SECONDS", 120)

    slow_started = threading.Event()
    release_slow = threading.Event()
    fast_started = threading.Event()
    deadline = time.monotonic() + 2.0

    def slow_engine(state):
        slow_started.set()
        release_slow.wait(timeout=3.0)

    def fast_engine(state):
        fast_started.set()

    state = scanner._default_state()
    slow_worker = threading.Thread(
        target=scanner._run_engine_loop,
        args=("slow-test", slow_engine, state, deadline),
        daemon=True,
    )
    fast_worker = threading.Thread(
        target=scanner._run_engine_loop,
        args=("fast-test", fast_engine, state, deadline),
        daemon=True,
    )

    try:
        slow_worker.start()
        assert slow_started.wait(timeout=0.5)
        fast_worker.start()
        assert fast_started.wait(timeout=0.5)
    finally:
        release_slow.set()
        monkeypatch.setattr(scanner, "RUNNING", False)
        slow_worker.join(timeout=1.0)
        fast_worker.join(timeout=1.0)
