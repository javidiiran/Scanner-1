"""Technical Ratings report formatting for Scanner 1."""

from typing import Any, Dict, List, Mapping, Optional


TIMEFRAMES = ("5m", "15m", "30m", "1h", "4h", "1d")


def _format_rating(result: Optional[Mapping[str, Any]]) -> str:
    """Format one Technical Ratings result."""
    if not result:
        return "Unavailable"

    rating = str(result.get("rating", "UNAVAILABLE")).upper()
    score = result.get("overall_score")

    if score is None:
        return rating.replace("_", " ")

    try:
        return f"{rating.replace('_', ' ')} ({float(score):+.3f})"
    except (TypeError, ValueError):
        return rating.replace("_", " ")


def _format_change(value: Any) -> str:
    """Format a percentage price change."""
    if value is None:
        return "Unavailable"

    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Unavailable"

    emoji = "🟢" if number > 0 else "🔴" if number < 0 else "⚪"
    return f"{emoji} {number:+.2f}%"


def _format_symbol_block(
    symbol: str,
    ratings_by_timeframe: Optional[Mapping[str, Mapping[str, Any]]],
    price_changes: Optional[Mapping[str, Any]],
) -> str:
    """Build the ratings section for one non-BTC symbol."""
    ratings_by_timeframe = ratings_by_timeframe or {}
    price_changes = price_changes or {}

    lines = [f"📊 {symbol}"]

    for timeframe in TIMEFRAMES:
        result = ratings_by_timeframe.get(timeframe)
        lines.append(
            f"  {timeframe}: {_format_rating(result)}"
        )

    lines.append(
        f"  تغییر ۱ ساعته: {_format_change(price_changes.get('1h'))}"
    )
    lines.append(
        f"  تغییر ۲۴ ساعته: {_format_change(price_changes.get('24h'))}"
    )

    return "\n".join(lines)


def build_ratings_report(
    direction: str,
    btc_ratings: Mapping[str, Mapping[str, Any]],
    symbols: List[str],
    ratings_by_symbol: Mapping[str, Mapping[str, Mapping[str, Any]]],
    price_changes: Mapping[str, Mapping[str, Any]],
    xaut_available: bool = True,
) -> str:
    """
    Build a complete BTC Technical Ratings report.

    Parameters:
        direction:
            BUY or SELL, determined by the independent BTC ratings engine.

        btc_ratings:
            BTC results keyed by timeframe. Expected keys:
            5m, 15m, 30m, 1h, 4h, 1d.

        symbols:
            Ordered list of XAUT followed by the ten ranked symbols.
            BTC must not be included in this list.

        ratings_by_symbol:
            Nested mapping:
            symbol -> timeframe -> Technical Ratings result.

        price_changes:
            Mapping:
            symbol -> {"1h": percentage, "24h": percentage}.

        xaut_available:
            Whether XAUT market data was available for this report.

    Returns:
        Plain-text Telegram message. This function does not send anything.
    """
    direction = str(direction).upper()

    if direction not in ("BUY", "SELL"):
        raise ValueError("direction must be BUY or SELL")

    signal_emoji = "🟢" if direction == "BUY" else "🔴"

    lines = [
        f"{signal_emoji} SCANNER 1 | BTC TECHNICAL RATINGS",
        f"جهت تأییدشده بیت‌کوین: {direction}",
        "",
        "━━━━━━━━━━━━━━━━━━",
        "₿ BITCOIN — PF_XBTUSD",
    ]

    for timeframe in TIMEFRAMES:
        result = btc_ratings.get(timeframe)
        lines.append(
            f"{timeframe}: {_format_rating(result)}"
        )

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━",
        "📋 XAUT و ۱۰ نماد برتر بازار",
        "",
    ])

    for symbol in symbols:
        if symbol == "PF_XAUTUSD" and not xaut_available:
            lines.extend([
                "🟡 XAUT — PF_XAUTUSD",
                "اطلاعات بازار در دسترس نیست.",
                "",
                "━━━━━━━━━━━━━━━━━━",
                "",
            ])
            continue

        symbol_ratings = ratings_by_symbol.get(symbol, {})
        changes = price_changes.get(symbol, {})

        lines.append(
            _format_symbol_block(
                symbol=symbol,
                ratings_by_timeframe=symbol_ratings,
                price_changes=changes,
            )
        )
        lines.extend([
            "",
            "━━━━━━━━━━━━━━━━━━",
            "",
        ])

    lines.append("Scanner 1 | Kraken Futures")

    return "\n".join(lines)
