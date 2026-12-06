"""SMTP email delivery service with TLS support and failure reporting."""

from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import urlencode

from backend.config import get_settings
from backend.email.templates import (
    build_password_reset_email,
    build_verification_email,
)

logger = logging.getLogger(__name__)


class EmailDeliveryError(Exception):
    """Raised when an email cannot be sent due to missing config or SMTP failure."""


def _record_dev_link(purpose: str, recipient_email: str, url: str) -> None:
    """Optionally log verification/reset links in development only for local inspection."""
    settings = get_settings()
    if settings.APP_ENV != "development" or not settings.DEV_LOG_EMAIL_LINKS:
        return

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "dev_email_links.log"
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(f"[{purpose}] {recipient_email} -> {url}\n")


def _open_authenticated_smtp(stage_ref: list[str]) -> smtplib.SMTP:
    """Open an authenticated TLS/SSL SMTP connection and return the active client."""
    settings = get_settings()
    if not settings.is_smtp_configured:
        raise EmailDeliveryError(
            "SMTP is not configured. Set SMTP_HOST, SMTP_PORT, and SMTP_FROM_EMAIL."
        )

    host = settings.SMTP_HOST.strip()
    port = settings.SMTP_PORT
    username = settings.SMTP_USERNAME.strip()
    password = settings.SMTP_PASSWORD

    tls_context = ssl.create_default_context()
    use_ssl = settings.SMTP_USE_SSL or port == 465
    stage_ref[0] = "connect"

    if use_ssl:
        logger.info("SMTP connecting via SSL (%s:%s).", host, port)
        server: smtplib.SMTP = smtplib.SMTP_SSL(host, port, timeout=30, context=tls_context)
        stage_ref[0] = "EHLO"
        server.ehlo()
    else:
        logger.info(
            "SMTP connecting via plain/STARTTLS (%s:%s, use_tls=%s).",
            host,
            port,
            settings.SMTP_USE_TLS,
        )
        server = smtplib.SMTP(host, port, timeout=30)
        stage_ref[0] = "EHLO"
        server.ehlo()

        if settings.SMTP_USE_TLS:
            stage_ref[0] = "STARTTLS"
            server.starttls(context=tls_context)
            stage_ref[0] = "EHLO"
            server.ehlo()

    if username and password:
        stage_ref[0] = "authentication"
        server.login(username, password)

    return server


def _close_smtp_quietly(server: smtplib.SMTP | None) -> None:
    if server is None:
        return
    try:
        server.quit()
    except (smtplib.SMTPException, OSError):
        try:
            server.close()
        except OSError:
            pass


def _handle_smtp_error(exc: Exception, stage: str, subject: str | None = None) -> EmailDeliveryError:
    target = f" for subject '{subject}'" if subject else ""
    logger.error("SMTP delivery failed at stage '%s'%s: %s", stage, target, type(exc).__name__)
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return EmailDeliveryError(
            "SMTP authentication rejected. Verify SMTP_USERNAME and your Gmail App Password."
        )
    if stage == "authentication" and isinstance(exc, smtplib.SMTPServerDisconnected):
        return EmailDeliveryError(
            "SMTP server closed the connection during authentication. "
            "Verify SMTP_USERNAME and that SMTP_PASSWORD is a valid 16-character Gmail App Password."
        )
    return EmailDeliveryError(f"Failed to deliver email via SMTP during {stage}.")


def verify_smtp_connection() -> None:
    """Verify SMTP configuration and server availability without sending an email."""
    stage_ref = ["connect"]
    server: smtplib.SMTP | None = None
    try:
        server = _open_authenticated_smtp(stage_ref)
    except (smtplib.SMTPException, OSError) as exc:
        raise _handle_smtp_error(exc, stage_ref[0]) from exc
    finally:
        _close_smtp_quietly(server)


def send_email(
    recipient_email: str,
    subject: str,
    plain_body: str,
    html_body: str,
) -> None:
    """Send an email via SMTP using TLS/SSL. Raises EmailDeliveryError on failure."""
    settings = get_settings()
    if not settings.is_smtp_configured:
        raise EmailDeliveryError(
            "SMTP is not configured. Set SMTP_HOST, SMTP_PORT, and SMTP_FROM_EMAIL."
        )

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings.SMTP_FROM_EMAIL.strip()
    message["To"] = recipient_email
    message.set_content(plain_body)
    message.add_alternative(html_body, subtype="html")

    stage_ref = ["connect"]
    server: smtplib.SMTP | None = None
    try:
        server = _open_authenticated_smtp(stage_ref)
        stage_ref[0] = "sendmail"
        server.send_message(message)
        logger.info("SMTP delivery completed for subject '%s'.", subject)
    except (smtplib.SMTPException, OSError) as exc:
        raise _handle_smtp_error(exc, stage_ref[0], subject=subject) from exc
    finally:
        _close_smtp_quietly(server)


def send_verification_email(recipient_email: str, raw_token: str) -> None:
    """Build and send an account verification email."""
    settings = get_settings()
    base_url = settings.FRONTEND_URL.rstrip("/")
    query = urlencode({"page": "verify-email", "token": raw_token})
    verification_url = f"{base_url}/?{query}"

    subject, plain_body, html_body = build_verification_email(
        verification_url=verification_url,
        expire_minutes=settings.EMAIL_VERIFICATION_EXPIRE_MINUTES,
    )
    send_email(recipient_email, subject, plain_body, html_body)
    _record_dev_link("verify-email", recipient_email, verification_url)


def send_password_reset_email(recipient_email: str, raw_token: str) -> None:
    """Build and send a password recovery email."""
    settings = get_settings()
    base_url = settings.FRONTEND_URL.rstrip("/")
    query = urlencode({"page": "reset-password", "token": raw_token})
    reset_url = f"{base_url}/?{query}"

    subject, plain_body, html_body = build_password_reset_email(
        reset_url=reset_url,
        expire_minutes=settings.PASSWORD_RESET_EXPIRE_MINUTES,
    )
    send_email(recipient_email, subject, plain_body, html_body)
    _record_dev_link("reset-password", recipient_email, reset_url)
