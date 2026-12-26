from services.smc_breakout import (
    Candle,
    OrderBlock,
    first_post_creation_breakout,
)


def candle(index, close):
    return Candle(
        time=index * 1800000,
        open=close,
        high=close + 1,
        low=close - 1,
        close=close,
    )


def test_bullish_breakout_must_be_after_box_creation():
    candles = [
        candle(0, 95.0),
        candle(1, 105.0),  # Box-creation candle is never eligible.
        candle(2, 101.0),  # First post-creation close above the box.
    ]
    bullish = OrderBlock(
        bar_high=100.0,
        bar_low=90.0,
        bias=1,
        source_index=0,
        created_index=1,
    )

    assert first_post_creation_breakout(bullish, candles) == (2, "BUY")


def test_bearish_breakout_is_first_post_creation_close_below_box():
    candles = [
        candle(0, 105.0),
        candle(1, 85.0),   # Box-creation candle is ignored.
        candle(2, 89.0),   # First later close below the red box.
    ]
    bearish = OrderBlock(
        bar_high=110.0,
        bar_low=90.0,
        bias=-1,
        source_index=0,
        created_index=1,
    )

    assert first_post_creation_breakout(bearish, candles) == (2, "SELL")


def test_historical_first_breakout_is_not_replayed_as_new_alert():
    candles = [
        candle(0, 95.0),
        candle(1, 95.0),
        candle(2, 101.0),  # First post-creation breakout.
        candle(3, 98.0),   # Current close is back inside the box.
    ]
    bullish = OrderBlock(
        bar_high=100.0,
        bar_low=90.0,
        bias=1,
        source_index=0,
        created_index=1,
    )

    result = first_post_creation_breakout(bullish, candles)
    assert result == (2, "BUY")
    assert result[0] != len(candles) - 1


def test_box_creation_candle_alone_never_triggers():
    candles = [
        candle(0, 95.0),
        candle(1, 105.0),
    ]
    bullish = OrderBlock(
        bar_high=100.0,
        bar_low=90.0,
        bias=1,
        source_index=0,
        created_index=1,
    )

    assert first_post_creation_breakout(bullish, candles) is None



def test_altcoins_are_not_scanned_or_reported_without_btc_trigger(monkeypatch):
    import threading
    import services.smc_breakout as smc

    scanned = []

    def scan_symbol(symbol):
        scanned.append(symbol)
        return None

    monkeypatch.setattr(smc, "_scan_symbol", scan_symbol)
    monkeypatch.setattr(
        smc,
        "get_all_tradeable_symbols",
        lambda: (_ for _ in ()).throw(
            AssertionError("Altcoin universe must not be fetched before BTC trigger")
        ),
    )
    monkeypatch.setattr(
        smc,
        "send_message",
        lambda message: (_ for _ in ()).throw(
            AssertionError("No report may be sent without a BTC trigger")
        ),
    )

    state = {
        "smc": {
            "cooldown_until": {},
            "last_alerted_event": {},
        }
    }

    smc.run_smc_breakout_engine(
        state=state,
        save_state=lambda current: None,
        state_lock=threading.Lock(),
    )

    # BTC alone authorizes SMC scanning; XAUT is informational only.
    assert scanned == [smc.BTC_SYMBOL]


def test_btc_smc_trigger_authorizes_report_even_without_altcoin_breakouts(monkeypatch):
    import threading
    import services.smc_breakout as smc

    scanned = []
    sent_messages = []
    saved_states = []

    btc_event = {
        "symbol": smc.BTC_SYMBOL,
        "direction": "BUY",
        "kind": "swing",
        "bias": 1,
        "low": 90.0,
        "high": 100.0,
        "close": 101.0,
        "candle_time": 900_000,
        "creation_time": 0,
        "event_id": "btc-breakout-1",
        "distance": 1.0,
        "_chart_candles": [],
        "_chart_boxes": [],
    }

    def scan_symbol(symbol, required_direction=None, lookback=1):
        scanned.append((symbol, required_direction, lookback))
        return btc_event if symbol == smc.BTC_SYMBOL else None

    monkeypatch.setattr(smc, "_scan_symbol", scan_symbol)
    monkeypatch.setattr(
        smc,
        "get_all_tradeable_symbols",
        lambda: [smc.BTC_SYMBOL, "PF_ETHUSD"],
    )
    monkeypatch.setattr(smc, "get_candles", lambda **kwargs: [])
    monkeypatch.setattr(smc, "get_all_tickers", lambda: [])
    monkeypatch.setattr(smc, "_create_smc_50_candle_chart", lambda **kwargs: None)
    monkeypatch.setattr(smc, "send_message", sent_messages.append)

    state = {
        "smc": {
            "cooldown_until": {},
            "last_alerted_event": {},
        }
    }

    smc.run_smc_breakout_engine(
        state=state,
        save_state=lambda current: saved_states.append(dict(current["smc"])),
        state_lock=threading.Lock(),
    )

    assert scanned[0] == (smc.BTC_SYMBOL, None, 1)
    assert ("PF_ETHUSD", "BUY", 3) in scanned
    assert len(sent_messages) == 1
    assert smc.BTC_SYMBOL in state["smc"]["cooldown_until"]
    assert "PF_ETHUSD" not in state["smc"]["cooldown_until"]
    assert state["smc"]["last_alerted_event"][smc.BTC_SYMBOL] == "btc-breakout-1"
    assert saved_states



def test_scan_symbol_accepts_same_direction_first_breakout_in_any_of_last_three_closed_candles(monkeypatch):
    import services.smc_breakout as smc

    candles = [
        candle(0, 95.0),
        candle(1, 95.0),
        candle(2, 95.0),
        candle(3, 95.0),
        candle(4, 95.0),
        candle(5, 95.0),   # Box created.
        candle(6, 95.0),
        candle(7, 95.0),
        candle(8, 101.0),  # First breakout: two candles before latest.
        candle(9, 99.0),
    ]
    bullish = OrderBlock(
        bar_high=100.0,
        bar_low=90.0,
        bias=1,
        source_index=4,
        created_index=5,
    )
    monkeypatch.setattr(smc, "_fetch_closed_smc_candles", lambda symbol: candles)
    monkeypatch.setattr(smc, "build_all_smc_boxes", lambda rows: [("swing", bullish)])

    event = smc._scan_symbol("PF_ETHUSD", required_direction="BUY", lookback=3)
    assert event is not None
    assert event["direction"] == "BUY"
    assert event["candle_time"] == candles[8].time


def test_scan_symbol_rejects_breakouts_older_than_three_candles_or_wrong_direction(monkeypatch):
    import services.smc_breakout as smc

    candles = [
        candle(0, 95.0),
        candle(1, 95.0),
        candle(2, 95.0),
        candle(3, 95.0),
        candle(4, 95.0),
        candle(5, 95.0),   # Box created.
        candle(6, 101.0),  # First breakout is too old.
        candle(7, 99.0),
        candle(8, 99.0),
        candle(9, 99.0),
    ]
    bullish = OrderBlock(
        bar_high=100.0,
        bar_low=90.0,
        bias=1,
        source_index=4,
        created_index=5,
    )
    monkeypatch.setattr(smc, "_fetch_closed_smc_candles", lambda symbol: candles)
    monkeypatch.setattr(smc, "build_all_smc_boxes", lambda rows: [("swing", bullish)])

    assert smc._scan_symbol("PF_ETHUSD", required_direction="BUY", lookback=3) is None

    candles[6] = candle(6, 95.0)
    candles[8] = candle(8, 101.0)
    assert smc._scan_symbol("PF_ETHUSD", required_direction="SELL", lookback=3) is None


def test_report_chart_survives_missing_impulse_data_and_short_price_history(monkeypatch):
    import services.smc_breakout as smc

    rows = [
        {
            "time": index * 1800000,
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 101.0,
            "volume": 10.0,
        }
        for index in range(60)
    ]
    monkeypatch.setattr(smc, "get_candles", lambda **kwargs: (
        rows if kwargs["timeframe"] == "30m"
        else (_ for _ in ()).throw(AssertionError("unexpected timeframe"))
    ))
    monkeypatch.setattr(smc, "build_all_smc_boxes", lambda candles: [])
    captured = {}

    def fake_chart(**kwargs):
        captured.update(kwargs)
        return "/tmp/report-chart.png"

    monkeypatch.setattr(smc, "_create_smc_50_candle_chart", fake_chart)

    result = smc.create_report_chart("PF_XBTUSD", "BUY")

    assert result == "/tmp/report-chart.png"
    assert len(captured["candles"]) == 60
    assert captured["boxes"] == []
    assert len(captured["impulse_candles"]) == 60


def test_old_historical_gap_does_not_block_latest_contiguous_smc_window(monkeypatch):
    import services.smc_breakout as smc

    interval = smc.INTERVAL_MS
    now_ms = 2_000_000_000_000
    expected_latest = (now_ms // interval) * interval - interval
    recent_start = expected_latest - 299 * interval

    def row(timestamp):
        return {
            "time": timestamp,
            "open": 100.0,
            "high": 102.0,
            "low": 98.0,
            "close": 101.0,
            "volume": 10.0,
        }

    # The long history contains one old missing interval.
    history_times = [
        recent_start - (250 - index) * interval
        for index in range(250)
    ]
    history_times.pop(40)
    history_rows = [row(timestamp) for timestamp in history_times]

    # The newest 300 closed candles are complete and end at the expected
    # latest closed 30m timestamp.
    recent_rows = [
        row(recent_start + index * interval)
        for index in range(300)
    ]

    monkeypatch.setattr(smc.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(
        smc,
        "get_candles",
        lambda **kwargs: (
            history_rows if kwargs["limit"] == smc.CANDLE_LIMIT
            else recent_rows
        ),
    )

    candles = smc._fetch_closed_smc_candles("PF_XBTUSD")

    assert len(candles) >= smc.MIN_CANDLES
    assert candles[-1].time == expected_latest
    assert all(
        current.time - previous.time == interval
        for previous, current in zip(candles, candles[1:])
    )

def test_alert_message_identifies_its_own_smc_timeframe():
    import services.smc_breakout as smc

    btc_event = {
        "direction": "BUY",
        "symbol": smc.BTC_SYMBOL,
        "kind": "internal",
        "low": 100.0,
        "high": 101.0,
        "close": 102.0,
        "creation_time": 0,
        "candle_time": 0,
    }

    message = smc._build_alert_message(btc_event, [])

    assert f"موتور مستقل SMC: {smc.TF}" in message
    assert f"فقط کندل‌های بسته‌شده {smc.TF}" in message
    assert f"آخرین کندل بسته‌شده {smc.TF}" in message


def test_breakout_ranking_follows_direction_and_puts_missing_changes_last():
    from services.smc_breakout import _sort_breakout_events

    buy_events = [
        {"symbol": "PF_A", "change24h": -3.0},
        {"symbol": "PF_B", "change24h": 8.0},
        {"symbol": "PF_C", "change24h": 2.0},
        {"symbol": "PF_D", "change24h": None},
    ]
    _sort_breakout_events(buy_events, "BUY")
    assert [item["symbol"] for item in buy_events] == [
        "PF_B", "PF_C", "PF_A", "PF_D"
    ]

    sell_events = [
        {"symbol": "PF_A", "change24h": -3.0},
        {"symbol": "PF_B", "change24h": 8.0},
        {"symbol": "PF_C", "change24h": -12.0},
        {"symbol": "PF_D", "change24h": None},
    ]
    _sort_breakout_events(sell_events, "SELL")
    assert [item["symbol"] for item in sell_events] == [
        "PF_C", "PF_A", "PF_B", "PF_D"
    ]


def test_six_timeframe_rating_circles_are_inline_with_each_symbol():
    from services.smc_breakout import (
        _build_alert_message,
        _format_smc_rating_circles,
        RATINGS_TIMEFRAMES,
    )

    ratings = {
        timeframe: {"all_rating": rating}
        for timeframe, rating in zip(
            RATINGS_TIMEFRAMES,
            ("STRONG_BUY", "BUY", "NEUTRAL", "SELL", "STRONG_SELL", "UNAVAILABLE"),
        )
    }
    assert _format_smc_rating_circles(ratings) == (
        "5m:🟢  15m:🟢  30m:⚪  1h:🔴  4h:🔴  1d:⚫"
    )

    btc = {
        "direction": "SELL", "symbol": "PF_XBTUSD", "kind": "swing",
        "low": 99.0, "high": 100.0, "close": 98.0,
        "creation_time": 0, "candle_time": 3_600_000,
    }
    alt = {
        "direction": "SELL", "symbol": "PF_ETHUSD",
        "change24h": -7.0, "change1h": -1.0,
        "candle_time": 7_200_000,
    }
    message = _build_alert_message(
        btc, [alt],
        ratings_by_symbol={"PF_XBTUSD": ratings, "PF_ETHUSD": ratings},
    )
    assert "مرتب‌سازی: بیشترین نزول روزانه به کمترین" in message
    assert message.count("ریت تکنیکال:") == 2
    assert "📊 وضعیت اطلاعاتی تکنیکال ریت" not in message
    eth_line = message.index("1. 🔴 PF_ETHUSD")
    assert message.index("ریت تکنیکال:", eth_line) > eth_line
