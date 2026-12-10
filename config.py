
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
