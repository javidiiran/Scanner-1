#!/usr/bin/env python3
"""Read-only live Kraken smoke test for Scanner 1 Technical Ratings.

No Telegram messages, state writes, orders, charts, or trading actions.
"""
from indicators.technical_ratings import calculate_technical_ratings
from services.market_data import get_rating_candles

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


if __name__ == "__main__":
    main()
