#!/usr/bin/env python3
"""Read-only live Kraken smoke test for Scanner 1 indicator engines.

No Telegram messages, state writes, orders, or trading actions are performed.
"""
from __future__ import annotations

import os

from indicators.macd import detect_impulse_macd_crossover
from indicators.technical_ratings import calculate_technical_ratings
from scanner import _create_impulse_macd_chart
from services.market_data import get_macd_candles, get_rating_candles

BTC = "PF_XBTUSD"
TIMEFRAMES = ("5m", "15m", "30m", "1h", "4h", "1d")


def main() -> None:
    for timeframe in TIMEFRAMES:
        candles = get_rating_candles(BTC, timeframe)
        if len(candles) < 220:
            raise RuntimeError(
                f"{timeframe}: expected at least 220 closed candles, got {len(candles)}"
            )
        result = calculate_technical_ratings(candles)
        if result["ma_vote_count"] != 15 or result["oscillator_vote_count"] != 11:
            raise RuntimeError(f"{timeframe}: incomplete Technical Ratings vote set")
        if result["total_vote_count"] != 26:
            raise RuntimeError(f"{timeframe}: expected 26 votes")
        print(
            f"BTC {timeframe}: candles={len(candles)} "
            f"MA={result['ma_score']:+.3f}/{result['ma_rating']} "
            f"OSC={result['oscillator_score']:+.3f}/{result['oscillator_rating']} "
            f"ALL={result['overall_score']:+.3f}/{result['all_rating']}"
        )

    macd_candles = get_macd_candles(BTC)
    if len(macd_candles) < 44:
        raise RuntimeError(f"30m Impulse MACD warm-up insufficient: {len(macd_candles)}")
    timestamps = [int(candle["time"]) for candle in macd_candles]
    crossover = detect_impulse_macd_crossover(macd_candles, timestamps)
    print(
        "BTC 30m Impulse MACD: "
        f"closed_candles={len(macd_candles)} "
        f"latest_crossover={getattr(crossover, 'direction', None)}"
    )

    chart_path = _create_impulse_macd_chart(
        symbol=BTC,
        candles=macd_candles,
        direction=getattr(crossover, "direction", "NEUTRAL"),
        limit=50,
    )
    try:
        if not os.path.isfile(chart_path) or os.path.getsize(chart_path) < 1000:
            raise RuntimeError("Impulse MACD chart output is missing or unexpectedly small")
        print(f"BTC 30m Impulse MACD chart: OK ({os.path.getsize(chart_path)} bytes)")
    finally:
        try:
            os.remove(chart_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
