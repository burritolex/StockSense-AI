"""Server-side session creation, validation, CSRF verification, and invalidation."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.security.tokens import constant_time_equals, generate_secure_token, hash_token
from database.models import UserSession, ensure_utc, utc_now


def create_session(db: Session, user_id: int) -> tuple[UserSession, str, str]:
    """Create a new server-side session and return (model, raw_session_token, raw_csrf_token)."""
    settings = get_settings()
    raw_session_token = generate_secure_token(32)
    raw_csrf_token = generate_secure_token(32)

    now = utc_now()
    expires_at = now + timedelta(hours=settings.SESSION_EXPIRE_HOURS)

    session_record = UserSession(
        user_id=user_id,
        session_token_hash=hash_token(raw_session_token),
        csrf_token_hash=hash_token(raw_csrf_token),
        created_at=now,
        expires_at=expires_at,
        revoked_at=None,
    )
    db.add(session_record)
    db.commit()
    db.refresh(session_record)
    return session_record, raw_session_token, raw_csrf_token


def get_valid_session(db: Session, raw_session_token: str | None) -> UserSession | None:
    """Look up an active, non-expired, non-revoked session for a verified user."""
    if not raw_session_token:
        return None

    token_digest = hash_token(raw_session_token)
    stmt = select(UserSession).where(
        UserSession.session_token_hash == token_digest,
        UserSession.revoked_at.is_(None),
    )
    session_record = db.scalar(stmt)
    if session_record is None:
        return None

    expires_at = ensure_utc(session_record.expires_at)
    if expires_at is None or expires_at <= utc_now():
        return None

    if session_record.user is None or not session_record.user.is_verified:
        return None

    return session_record


def verify_csrf_token(session_record: UserSession, provided_csrf_token: str | None) -> bool:
    """Verify the request's CSRF token against the session-bound CSRF hash."""
    if not provided_csrf_token:
        return False
    provided_hash = hash_token(provided_csrf_token)
    return constant_time_equals(session_record.csrf_token_hash, provided_hash)


def invalidate_session(db: Session, session_record: UserSession) -> None:
    """Revoke a single active session so it cannot be reused."""
    session_record.revoked_at = utc_now()
    db.add(session_record)
    db.commit()


def invalidate_user_sessions(
    db: Session,
    user_id: int,
    exclude_session_id: int | None = None,
) -> int:
    """Revoke all active sessions for a user (optionally keeping one current session)."""
    stmt = (
        update(UserSession)
        .where(
            UserSession.user_id == user_id,
            UserSession.revoked_at.is_(None),
        )
        .values(revoked_at=utc_now())
    )
    if exclude_session_id is not None:
        stmt = stmt.where(UserSession.id != exclude_session_id)

    result = db.execute(stmt)
    db.commit()
    return int(result.rowcount or 0)
