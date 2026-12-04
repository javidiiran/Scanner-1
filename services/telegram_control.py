"""Telegram inline-button controller for Scanner 1 manual status reports.

This is an additive control-plane extension. It never calls either
automatic signal engine and does not read or write scanner state.
"""
import logging
import threading
import time

import requests

from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)
API = "https://api.telegram.org"
CALLBACK_DATA = "scanner1_current_status"
POLL_TIMEOUT = 25
_status_lock = threading.Lock()


def _url(method):
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured")
    return f"{API}/bot{TELEGRAM_BOT_TOKEN}/{method}"


def _post(method, payload):
    response = requests.post(
        _url(method), json=payload, timeout=15
    )
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("description", f"Telegram {method} failed"))
    return data.get("result")


def _send_control_button():
    _post("sendMessage", {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": "🎛 کنترل Scanner 1\nبرای دریافت وضعیت فعلی BTC و نمادها بر اساس Technical Ratings، دکمه زیر را بزنید. این درخواست هیچ سیگنال یا وضعیت خودکاری را تغییر نمی‌دهد.",
        "reply_markup": {
            "inline_keyboard": [[{
                "text": "📊 گزارش دستی Technical Ratings",
                "callback_data": CALLBACK_DATA,
            }]]
        },
        "disable_web_page_preview": True,
    })


def _answer_callback(callback_id, text="درخواست دریافت وضعیت ثبت شد؛ گزارش پس از محاسبه ارسال می‌شود."):
    try:
        _post("answerCallbackQuery", {
            "callback_query_id": callback_id,
            "text": text,
            "show_alert": False,
        })
    except Exception:
        logger.exception("Could not answer Telegram callback query")


def _run_status_once(callback):
    if not _status_lock.acquire(blocking=False):
        logger.info("Manual status request ignored: one is already running")
        try:
            _post("sendMessage", {
                "chat_id": TELEGRAM_CHAT_ID,
                "text": "⏳ گزارش وضعیت قبلی هنوز در حال آماده‌سازی است؛ لطفاً پس از دریافت آن دوباره دکمه را بزنید.",
            })
        except Exception:
            logger.exception("Could not notify about an active manual status request")
        return
    try:
        callback()
    except Exception:
        logger.exception("Manual Scanner 1 status report failed")
    finally:
        _status_lock.release()


def run_telegram_control_loop(on_status_request, is_running):
    """Publish the inline button and poll Telegram while Scanner 1 is alive."""
    try:
        _send_control_button()
        logger.info("Telegram manual-status button published")
    except Exception:
        logger.exception("Could not publish Telegram manual-status button")

    offset = None
    while is_running():
        try:
            params = {"timeout": POLL_TIMEOUT, "allowed_updates": '["callback_query"]'}
            if offset is not None:
                params["offset"] = offset
            response = requests.get(
                _url("getUpdates"), params=params,
                timeout=POLL_TIMEOUT + 10,
            )
            response.raise_for_status()
            payload = response.json()
            if not payload.get("ok"):
                raise RuntimeError(payload.get("description", "Telegram getUpdates failed"))

            for update in payload.get("result", []):
                offset = int(update["update_id"]) + 1
                query = update.get("callback_query") or {}
                if query.get("data") != CALLBACK_DATA:
                    continue

                message = query.get("message") or {}
                chat = message.get("chat") or {}
                if str(chat.get("id")) != str(TELEGRAM_CHAT_ID):
                    _answer_callback(query.get("id"), "این دکمه برای این گفتگو مجاز نیست.")
                    continue

                _answer_callback(query.get("id"))
                threading.Thread(
                    target=_run_status_once,
                    args=(on_status_request,),
                    name="manual-status-report",
                    daemon=True,
                ).start()

        except requests.RequestException:
            if is_running():
                logger.exception("Telegram button polling request failed")
                time.sleep(3)
        except Exception:
            if is_running():
                logger.exception("Telegram button polling failed")
                time.sleep(3)
