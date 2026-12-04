
import os

# =========================
# Kraken Futures
# =========================

KRAKEN_FUTURES_BASE = (
    "https://futures.kraken.com/derivatives/api/v3"
)

KRAKEN_CHARTS_BASE = (
    "https://futures.kraken.com/api/charts/v1"
)

BTC_SYMBOL = "PF_XBTUSD"
XAUT_SYMBOL = "PF_XAUTUSD"

# Only perpetual futures contracts are used for ranking.
PERPETUAL_PREFIX = "PF_"

# =========================
# Scanner schedule
# =========================

SCAN_INTERVAL_SECONDS = int(
    os.getenv("SCAN_INTERVAL_SECONDS", "120")
)

# =========================
# MACD engine
# =========================

MACD_TIMEFRAME = "30m"
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

MACD_CHART_CANDLES = 50
MACD_REPORT_SYMBOL_COUNT = 10

# =========================
# Technical Ratings engine
# =========================

# These four primary timeframes control report confirmation.
# All other configured timeframes are display-only.
RATINGS_TRIGGER_TIMEFRAMES = [
    "5m",
    "15m",
    "30m",
    "1h",
]

RATINGS_DISPLAY_TIMEFRAMES = [
    "5m",
    "15m",
    "30m",
    "1h",
    "4h",
    "1d",
]

RATINGS_REPORT_SYMBOL_COUNT = 10

# Scanner 7.95 internal Technical Ratings thresholds
RATING_STRONG_SELL = -0.5
RATING_SELL = -0.1
RATING_BUY = 0.1
RATING_STRONG_BUY = 0.5

# =========================
# Telegram
# =========================

TELEGRAM_BOT_TOKEN = os.getenv(
    "TELEGRAM_BOT_TOKEN", ""
)

TELEGRAM_CHAT_ID = os.getenv(
    "TELEGRAM_CHAT_ID", ""
)

# =========================
# Storage
# =========================

STATE_FILE = os.getenv(
    "STATE_FILE", "state.json"
)

# =========================
# HTTP
# =========================

HTTP_TIMEOUT = 20
HTTP_RETRIES = 3

USER_AGENT = "Scanner-1/1.0"
