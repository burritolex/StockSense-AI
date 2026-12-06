"""Business logic for registration, authentication, verification, recovery, and profile management."""

from __future__ import annotations

import ipaddress
import logging
from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.email.smtp_service import (
    send_password_reset_email,
    send_verification_email,
    verify_smtp_connection,
)
from backend.rate_limit import rate_limiter
from backend.security.hashing import hash_password, needs_rehash, verify_password
from backend.security.sessions import (
    create_session,
    invalidate_user_sessions,
)
from backend.security.tokens import generate_secure_token, hash_token
from database.models import (
    EmailVerificationToken,
    PasswordResetToken,
    User,
    UserSession,
    ensure_utc,
    utc_now,
)

logger = logging.getLogger(__name__)

# Precomputed dummy Argon2id hash to equalize verification timing for unknown emails.
_DUMMY_ARGON2_HASH = hash_password("StockSense-Dummy-Timing-Guard!2026")


def _is_loopback_ip(client_ip: str) -> bool:
    """Return True if client_ip is a loopback address (e.g. local Streamlit BFF)."""
    try:
        return ipaddress.ip_address(client_ip).is_loopback
    except ValueError:
        return False


def _rate_limit_keys(prefix: str, email: str, client_ip: str) -> list[str]:
    """Build rate-limit keys: always per-account, plus per-IP for non-loopback clients."""
    keys = [f"{prefix}:email:{email}"]
    if not _is_loopback_ip(client_ip):
        keys.append(f"{prefix}:ip:{client_ip}")
    return keys


class DuplicateEmailError(Exception):
    """Raised when registering with an already-existing email."""


class InvalidCredentialsError(Exception):
    """Raised on invalid email or password."""


class EmailNotVerifiedError(Exception):
    """Raised when a valid user attempts login before verifying their email."""


class InvalidOrExpiredTokenError(Exception):
    """Raised when a verification or password reset token is invalid, used, or expired."""


class RateLimitExceededError(Exception):
    """Raised when an action exceeds its configured rate limit."""

    def __init__(self, retry_after: int, message: str) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def register_user(db: Session, email: str, password: str) -> User:
    """Create a new unverified user and dispatch an SMTP email verification token."""
    settings = get_settings()
    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        raise DuplicateEmailError("An account with this email already exists.")

    now = utc_now()
    user = User(
        email=email,
        password_hash=hash_password(password),
        is_verified=False,
        created_at=now,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateEmailError("An account with this email already exists.") from exc

    raw_token = generate_secure_token(32)
    verification_record = EmailVerificationToken(
        user_id=user.id,
        token_hash=hash_token(raw_token),
        expires_at=now + timedelta(minutes=settings.EMAIL_VERIFICATION_EXPIRE_MINUTES),
        used_at=None,
    )
    db.add(verification_record)
    db.flush()

    try:
        send_verification_email(user.email, raw_token)
    except Exception:
        # Roll back user + token creation so failed SMTP never leaves an unusable orphan
        # or pretends an email was sent.
        db.rollback()
        raise

    db.commit()
    db.refresh(user)
    return user


def authenticate_user(
    db: Session,
    email: str,
    password: str,
    client_ip: str,
) -> tuple[User, UserSession, str, str]:
    """Authenticate credentials with rate limiting and issue a server-side session."""
    settings = get_settings()
    max_attempts = settings.LOGIN_RATE_LIMIT_MAX_ATTEMPTS
    window = settings.LOGIN_RATE_LIMIT_WINDOW_SECONDS

    keys = _rate_limit_keys("login", email, client_ip)
    email_key = keys[0]

    for key in keys:
        limited, retry_after = rate_limiter.is_limited(key, max_attempts, window)
        if limited:
            raise RateLimitExceededError(
                retry_after=retry_after,
                message="Too many login attempts. Please try again later.",
            )

    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        verify_password(password, _DUMMY_ARGON2_HASH)
        for key in keys:
            rate_limiter.record(key, window)
        raise InvalidCredentialsError("Invalid email or password.")

    if not verify_password(password, user.password_hash):
        for key in keys:
            rate_limiter.record(key, window)
        raise InvalidCredentialsError("Invalid email or password.")

    if not user.is_verified:
        raise EmailNotVerifiedError(
            "Please verify your email address before logging in."
        )

    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
        db.add(user)
        db.commit()

    rate_limiter.reset(email_key)
    session_record, raw_session_token, raw_csrf_token = create_session(db, user.id)
    return user, session_record, raw_session_token, raw_csrf_token


def verify_email_token(db: Session, raw_token: str) -> User:
    """Validate and consume a single-use email verification token."""
    if not raw_token or not raw_token.strip():
        raise InvalidOrExpiredTokenError("Invalid or expired verification token.")

    digest = hash_token(raw_token.strip())
    token_record = db.scalar(
        select(EmailVerificationToken).where(
            EmailVerificationToken.token_hash == digest
        )
    )
    if token_record is None or token_record.used_at is not None:
        raise InvalidOrExpiredTokenError("Invalid or expired verification token.")

    now = utc_now()
    expires_at = ensure_utc(token_record.expires_at)
    if expires_at is None or expires_at <= now:
        raise InvalidOrExpiredTokenError("Verification token has expired.")

    user = db.scalar(select(User).where(User.id == token_record.user_id))
    if user is None:
        raise InvalidOrExpiredTokenError("Invalid or expired verification token.")

    user.is_verified = True
    token_record.used_at = now
    db.add(user)
    db.add(token_record)

    # Invalidate any other outstanding verification tokens for this user.
    db.execute(
        update(EmailVerificationToken)
        .where(
            EmailVerificationToken.user_id == user.id,
            EmailVerificationToken.id != token_record.id,
            EmailVerificationToken.used_at.is_(None),
        )
        .values(used_at=now)
    )

    db.commit()
    db.refresh(user)
    return user


def resend_verification_email(db: Session, email: str, client_ip: str) -> None:
    """Issue a new verification email for an unverified user without enumerating accounts."""
    settings = get_settings()
    max_attempts = settings.EMAIL_RATE_LIMIT_MAX_ATTEMPTS
    window = settings.EMAIL_RATE_LIMIT_WINDOW_SECONDS

    for key in _rate_limit_keys("resend", email, client_ip):
        allowed, retry_after = rate_limiter.check_and_record(key, max_attempts, window)
        if not allowed:
            raise RateLimitExceededError(
                retry_after=retry_after,
                message="Too many verification requests. Please try again later.",
            )

    user = db.scalar(select(User).where(User.email == email))
    if user is None or user.is_verified:
        # Check SMTP availability uniformly so outages do not reveal account status.
        verify_smtp_connection()
        return

    now = utc_now()
    db.execute(
        update(EmailVerificationToken)
        .where(
            EmailVerificationToken.user_id == user.id,
            EmailVerificationToken.used_at.is_(None),
        )
        .values(used_at=now)
    )

    raw_token = generate_secure_token(32)
    token_record = EmailVerificationToken(
        user_id=user.id,
        token_hash=hash_token(raw_token),
        expires_at=now + timedelta(minutes=settings.EMAIL_VERIFICATION_EXPIRE_MINUTES),
        used_at=None,
    )
    db.add(token_record)
    db.flush()

    try:
        send_verification_email(user.email, raw_token)
    except Exception:
        db.rollback()
        raise

    db.commit()


def request_password_reset(db: Session, email: str, client_ip: str) -> None:
    """Create and email a single-use password reset token without leaking account existence."""
    settings = get_settings()
    max_attempts = settings.EMAIL_RATE_LIMIT_MAX_ATTEMPTS
    window = settings.EMAIL_RATE_LIMIT_WINDOW_SECONDS

    for key in _rate_limit_keys("forgot", email, client_ip):
        allowed, retry_after = rate_limiter.check_and_record(key, max_attempts, window)
        if not allowed:
            raise RateLimitExceededError(
                retry_after=retry_after,
                message="Too many password reset requests. Please try again later.",
            )

    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        # Verify SMTP availability uniformly so SMTP failures never act as an email oracle.
        verify_smtp_connection()
        return

    now = utc_now()
    db.execute(
        update(PasswordResetToken)
        .where(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.used_at.is_(None),
        )
        .values(used_at=now)
    )

    raw_token = generate_secure_token(32)
    reset_record = PasswordResetToken(
        user_id=user.id,
        token_hash=hash_token(raw_token),
        expires_at=now + timedelta(minutes=settings.PASSWORD_RESET_EXPIRE_MINUTES),
        used_at=None,
    )
    db.add(reset_record)
    db.flush()

    try:
        send_password_reset_email(user.email, raw_token)
    except Exception:
        db.rollback()
        raise

    db.commit()


def reset_password_with_token(db: Session, raw_token: str, new_password: str) -> None:
    """Reset user password with a valid token and revoke all active sessions."""
    digest = hash_token(raw_token)
    token_record = db.scalar(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == digest)
    )
    if token_record is None or token_record.used_at is not None:
        raise InvalidOrExpiredTokenError("Invalid or expired password reset token.")

    now = utc_now()
    expires_at = ensure_utc(token_record.expires_at)
    if expires_at is None or expires_at <= now:
        raise InvalidOrExpiredTokenError("Password reset token has expired.")

    user = db.scalar(select(User).where(User.id == token_record.user_id))
    if user is None:
        raise InvalidOrExpiredTokenError("Invalid or expired password reset token.")

    user.password_hash = hash_password(new_password)
    token_record.used_at = now
    db.add(user)
    db.add(token_record)

    db.execute(
        update(PasswordResetToken)
        .where(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.id != token_record.id,
            PasswordResetToken.used_at.is_(None),
        )
        .values(used_at=now)
    )

    db.commit()
    invalidate_user_sessions(db, user.id)


def change_user_password(
    db: Session,
    user: User,
    current_password: str,
    new_password: str,
) -> tuple[UserSession, str, str]:
    """Change password, revoke all old sessions, and issue a rotated session + CSRF token."""
    if not verify_password(current_password, user.password_hash):
        raise InvalidCredentialsError("Current password is incorrect.")

    user.password_hash = hash_password(new_password)
    db.add(user)
    db.commit()

    invalidate_user_sessions(db, user.id)
    return create_session(db, user.id)


def delete_user_account(db: Session, user: User) -> None:
    """Permanently delete a user account and all associated sessions/tokens."""
    db.delete(user)
    db.commit()
