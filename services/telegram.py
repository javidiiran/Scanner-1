
"""
Scanner 1 - Telegram Service

Sends text messages and chart images.
No trading or order execution.
"""

import logging
import os
import time
from typing import Dict, List, Optional, Sequence

import requests

from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    HTTP_TIMEOUT,
    HTTP_RETRIES,
)


logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"

MAX_MESSAGE_LENGTH = 4000
MAX_CAPTION_LENGTH = 1000
MAX_MEDIA_GROUP_SIZE = 10


class TelegramError(RuntimeError):
    """Raised when Telegram delivery fails."""


def _validate_config():
    if not TELEGRAM_BOT_TOKEN:
        raise TelegramError(
            "TELEGRAM_BOT_TOKEN is not configured"
        )

    if not TELEGRAM_CHAT_ID:
        raise TelegramError(
            "TELEGRAM_CHAT_ID is not configured"
        )


def _api_url(method: str) -> str:
    _validate_config()

    return (
        f"{TELEGRAM_API}/bot"
        f"{TELEGRAM_BOT_TOKEN}/{method}"
    )


def _post(
    method: str,
    data: Optional[dict] = None,
    files=None,
) -> dict:
    """
    Send a Telegram Bot API request with retries.
    """

    url = _api_url(method)

    last_error = None

    for attempt in range(HTTP_RETRIES):
        try:
            response = requests.post(
                url,
                data=data,
                files=files,
                timeout=HTTP_TIMEOUT,
            )

            if response.status_code == 429:
                try:
                    retry_after = int(
                        response.json()
                        .get("parameters", {})
                        .get("retry_after", 5)
                    )
                except (ValueError, TypeError):
                    retry_after = 5

                time.sleep(
                    min(max(retry_after, 1), 60)
                )
                continue

            response.raise_for_status()

            result = response.json()

            if not result.get("ok"):
                raise TelegramError(
                    result.get(
                        "description",
                        "Telegram API returned an error",
                    )
                )

            return result

        except (
            requests.RequestException,
            ValueError,
            TelegramError,
        ) as exc:

            last_error = exc

            logger.warning(
                "Telegram %s failed (%s/%s): %s",
                method,
                attempt + 1,
                HTTP_RETRIES,
                exc,
            )

            if attempt < HTTP_RETRIES - 1:
                time.sleep(attempt + 1)

    raise TelegramError(
        f"Telegram {method} failed: {last_error}"
    )


def _split_text(
    text: str,
    limit: int = MAX_MESSAGE_LENGTH,
) -> List[str]:
    """
    Split long text without losing content.
    """

    text = str(text)

    if len(text) <= limit:
        return [text]

    chunks = []

    while len(text) > limit:
        split_at = text.rfind(
            "\n",
            0,
            limit,
        )

        if split_at < limit // 2:
            split_at = text.rfind(
                " ",
                0,
                limit,
            )

        if split_at < limit // 2:
            split_at = limit

        chunks.append(text[:split_at].strip())
        text = text[split_at:].strip()

    if text:
        chunks.append(text)

    return chunks


# ============================================================
# Text messages
# ============================================================

def send_message(
    text: str,
    parse_mode: Optional[str] = None,
    disable_notification: bool = False,
) -> List[dict]:
    """
    Send a text message.

    Long messages are automatically split.
    """

    _validate_config()

    if not text:
        raise ValueError("Message text is empty")

    results = []

    for chunk in _split_text(text):
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk,
            "disable_notification": (
                disable_notification
            ),
        }

        if parse_mode:
            payload["parse_mode"] = parse_mode

        result = _post(
            "sendMessage",
            data=payload,
        )

        results.append(result)

    return results


# ============================================================
# Single photo
# ============================================================

def send_photo(
    image_path: str,
    caption: Optional[str] = None,
    disable_notification: bool = False,
) -> dict:
    """
    Send one image.
    """

    _validate_config()

    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)

    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "disable_notification": (
            disable_notification
        ),
    }

    if caption:
        payload["caption"] = caption[
            :MAX_CAPTION_LENGTH
        ]

    with open(image_path, "rb") as image_file:
        result = _post(
            "sendPhoto",
            data=payload,
            files={
                "photo": image_file,
            },
        )

    return result


# ============================================================
# Multiple photos
# ============================================================

def send_media_group(
    image_items: Sequence[Dict],
) -> dict:
    """
    Send up to 10 images as one Telegram media group.

    Each item:
        {
            "path": "/path/to/image.png",
            "caption": "Optional caption"
        }
    """

    _validate_config()

    if not image_items:
        raise ValueError("Image list is empty")

    if len(image_items) > MAX_MEDIA_GROUP_SIZE:
        raise ValueError(
            "A Telegram media group supports at most 10 images"
        )

    opened_files = []
    uploaded_files = {}

    try:
        media = []

        for index, item in enumerate(image_items):
            path = item["path"]

            if not os.path.isfile(path):
                raise FileNotFoundError(path)

            file_handle = open(path, "rb")

            opened_files.append(file_handle)

            attachment_name = f"image{index}"

            uploaded_files[attachment_name] = (
                os.path.basename(path),
                file_handle,
                "image/png",
            )

            media_item = {
                "type": "photo",
                "media": f"attach://{attachment_name}",
            }

            caption = item.get("caption")

            if caption and index == 0:
                media_item["caption"] = caption[
                    :MAX_CAPTION_LENGTH
                ]

            media.append(media_item)

        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "media": __import__("json").dumps(
                media,
                ensure_ascii=False,
            ),
        }

        return _post(
            "sendMediaGroup",
            data=payload,
            files=uploaded_files,
        )

    finally:
        for file_handle in opened_files:
            try:
                file_handle.close()
            except Exception:
                pass


def send_ordered_images(
    image_items: Sequence[Dict],
) -> List[dict]:
    """
    Send images in their original order.

    Telegram allows up to 10 images per media group.
    For 12 images, this function sends:
        Group 1: images 1-10
        Group 2: images 11-12

    Each item:
        {
            "path": "/path/to/chart.png",
            "caption": "Optional caption"
        }
    """

    _validate_config()

    if not image_items:
        raise ValueError("Image list is empty")

    results = []
    failed_images = []

    for start in range(
        0,
        len(image_items),
        MAX_MEDIA_GROUP_SIZE,
    ):
        group = image_items[
            start:start + MAX_MEDIA_GROUP_SIZE
        ]

        try:
            result = send_media_group(group)
            results.append(result)
        except Exception:
            logger.exception(
                "Telegram media group failed for images %s-%s; "
                "retrying each image separately",
                start + 1,
                start + len(group),
            )
            for item in group:
                try:
                    results.append(
                        send_photo(
                            image_path=item["path"],
                            caption=item.get("caption"),
                        )
                    )
                except Exception:
                    failed_images.append(item.get("path", "<unknown>"))
                    logger.exception(
                        "Could not send report image individually: %s",
                        item.get("path", "<unknown>"),
                    )

        # Small delay between media groups.
        if start + MAX_MEDIA_GROUP_SIZE < len(image_items):
            time.sleep(1)

    if failed_images:
        logger.error(
            "Telegram image delivery finished with %s failed image(s) "
            "out of %s: %s",
            len(failed_images),
            len(image_items),
            ", ".join(failed_images),
        )

    if not results:
        raise TelegramError(
            f"All {len(image_items)} report image(s) failed to send"
        )

    return results


# ============================================================
# Report helpers
# ============================================================

def send_manual_status_button() -> dict:
    """
    Publish the always-current manual-status button and its explanation
    before the report content, so the control is visible at the top.

    A separate message is required because Telegram media groups do not
    support attaching an inline keyboard to the whole group.
    """
    reply_markup = {
        "inline_keyboard": [[{
            "text": "📊 گزارش لحظه‌ای موتور یک‌ساعته",
            "callback_data": "scanner1_current_status",
        }]]
    }
    return _post(
        "sendMessage",
        data={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": "برای اسکن مجدد و دریافت گزارش لحظه‌ای موتور یک‌ساعته، دکمه زیر را بزنید:",
            "reply_markup": __import__("json").dumps(
                reply_markup, ensure_ascii=False
            ),
            "disable_web_page_preview": "true",
        },
    )


def send_signal_report(
    direction: str,
    message: str,
    images: Optional[Sequence[Dict]] = None,
) -> bool:
    """
    Send one complete signal report.

    The live-status explanation and button are sent first, followed by
    report text and images in supplied order.
    """

    direction = direction.upper()

    if direction not in ("BUY", "SELL"):
        raise ValueError(
            "Direction must be BUY or SELL"
        )

    if not message:
        raise ValueError("Report message is empty")

    logger.info(
        "Sending %s report to Telegram",
        direction,
    )

    # Put the live-status explanation and button at the beginning
    # of each report, before its text and chart images.
    try:
        send_manual_status_button()
    except Exception:
        logger.exception(
            "Could not place the manual status button before %s report",
            direction,
        )

    send_message(message)

    if images:
        send_ordered_images(images)

    logger.info(
        "%s report delivery completed",
        direction,
    )

    return True


def send_engine_error(
    engine_name: str,
    error: Exception,
):
    """
    Send an operational error notification.
    """

    message = (
        "⚠️ Scanner 1 error\n\n"
        f"Engine: {engine_name}\n"
        f"Error: {str(error)[:2500]}"
    )

    try:
        send_message(message)
    except Exception:
        logger.exception(
            "Could not send Telegram error notification"
        )
