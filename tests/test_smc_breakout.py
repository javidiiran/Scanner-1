from services.smc_breakout import (
    Candle,
    OrderBlock,
    first_post_creation_breakout,
)


def candle(index, close):
    return Candle(
        time=index * 900_000,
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
