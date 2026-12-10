"""Disabled legacy Telegram control for Technical Ratings.

Scanner 1 no longer publishes or accepts manual Technical Ratings reports.
The SMC reporting workflow is the only active Telegram reporting path.
"""


def run_telegram_control_loop(on_status_request=None, is_running=None):
    """Compatibility no-op: manual Technical Ratings controls are disabled."""
    return None
