"""Development-only CLI tool to verify live SMTP delivery using local .env settings."""

from __future__ import annotations

import logging
import sys

from backend.config import get_settings
from backend.email.smtp_service import EmailDeliveryError, send_email

_PLACEHOLDER_MARKERS = (
    "your-email@gmail.com",
    "your-gmail-app-password",
)


def run_dev_smtp_test() -> int:
    """Send a simple test email to the configured SMTP user in development mode."""
    get_settings.cache_clear()
    settings = get_settings()

    if settings.APP_ENV != "development":
        print("SMTP live test is restricted to APP_ENV=development.", file=sys.stderr)
        return 1

    if not settings.is_smtp_configured:
        print(
            "SMTP test failed: SMTP_HOST, SMTP_PORT, and SMTP_FROM_EMAIL must be set in .env.",
            file=sys.stderr,
        )
        return 1

    recipient = (settings.SMTP_USERNAME or settings.SMTP_FROM_EMAIL).strip()
    if (
        not recipient
        or not settings.SMTP_PASSWORD.strip()
        or recipient in _PLACEHOLDER_MARKERS
        or settings.SMTP_PASSWORD.strip() in _PLACEHOLDER_MARKERS
    ):
        print(
            "SMTP test failed: Populate real Gmail SMTP_USERNAME, SMTP_PASSWORD (App Password), "
            "and SMTP_FROM_EMAIL in .env before running this check.",
            file=sys.stderr,
        )
        return 1

    subject = "StockSense AI — Live SMTP Verification"
    plain_body = (
        "This is a development-only verification message from StockSense AI.\n"
        "Your SMTP STARTTLS configuration is working."
    )
    html_body = (
        "<html><body style='font-family:Arial,sans-serif;color:#0F172A;'>"
        "<h2>StockSense AI — SMTP Verification</h2>"
        "<p>This development-only test email confirms your SMTP STARTTLS configuration is working.</p>"
        "</body></html>"
    )

    try:
        send_email(recipient, subject, plain_body, html_body)
    except EmailDeliveryError as exc:
        print(f"SMTP test failed: {exc}", file=sys.stderr)
        return 1

    print("SMTP test succeeded: verification email delivered to configured recipient.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    raise SystemExit(run_dev_smtp_test())
