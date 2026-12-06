"""Database schema, constraints, UTC timestamps, and cascade deletion tests."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import Engine, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.security.hashing import hash_password
from backend.security.tokens import generate_secure_token, hash_token
from database.models import (
    EmailVerificationToken,
    PasswordResetToken,
    User,
    UserSession,
    ensure_utc,
    utc_now,
)


def test_database_initialization_creates_expected_tables(db_engine: Engine) -> None:
    inspector = inspect(db_engine)
    tables = set(inspector.get_table_names())
    expected = {
        "users",
        "sessions",
        "email_verification_tokens",
        "password_reset_tokens",
        "alembic_version",
    }
    assert expected.issubset(tables)


def test_unique_email_constraint_enforced(db_session: Session) -> None:
    user1 = User(
        email="investor@example.com",
        password_hash=hash_password("StrongPass!123"),
        is_verified=False,
        created_at=utc_now(),
    )
    user2 = User(
        email="investor@example.com",
        password_hash=hash_password("StrongPass!456"),
        is_verified=False,
        created_at=utc_now(),
    )
    db_session.add(user1)
    db_session.commit()

    db_session.add(user2)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_user_deletion_cascades_sessions_and_tokens(db_session: Session) -> None:
    now = utc_now()
    user = User(
        email="cascade@example.com",
        password_hash=hash_password("StrongPass!123"),
        is_verified=True,
        created_at=now,
    )
    db_session.add(user)
    db_session.flush()

    session_obj = UserSession(
        user_id=user.id,
        session_token_hash=hash_token(generate_secure_token()),
        csrf_token_hash=hash_token(generate_secure_token()),
        created_at=now,
        expires_at=now + timedelta(hours=24),
    )
    verify_token = EmailVerificationToken(
        user_id=user.id,
        token_hash=hash_token(generate_secure_token()),
        expires_at=now + timedelta(minutes=60),
    )
    reset_token = PasswordResetToken(
        user_id=user.id,
        token_hash=hash_token(generate_secure_token()),
        expires_at=now + timedelta(minutes=30),
    )
    db_session.add_all([session_obj, verify_token, reset_token])
    db_session.commit()

    user_id = user.id
    assert ensure_utc(user.created_at) is not None

    db_session.delete(user)
    db_session.commit()

    assert db_session.scalar(select(User).where(User.id == user_id)) is None
    assert db_session.scalar(select(UserSession).where(UserSession.user_id == user_id)) is None
    assert (
        db_session.scalar(
            select(EmailVerificationToken).where(EmailVerificationToken.user_id == user_id)
        )
        is None
    )
    assert (
        db_session.scalar(
            select(PasswordResetToken).where(PasswordResetToken.user_id == user_id)
        )
        is None
    )


def test_alembic_migration_connection_enables_sqlite_foreign_keys(
    test_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alembic.runtime.environment import EnvironmentContext
    from sqlalchemy import text
    from database.database import run_migrations

    observed_fk_pragma: list[int | None] = []
    orig_configure = EnvironmentContext.configure

    def _spy_configure(self: EnvironmentContext, **kwargs: object) -> None:
        conn = kwargs.get("connection")
        if conn is not None:
            observed_fk_pragma.append(conn.execute(text("PRAGMA foreign_keys")).scalar())
        orig_configure(self, **kwargs)

    monkeypatch.setattr(EnvironmentContext, "configure", _spy_configure)
    run_migrations(test_db_url)
    assert observed_fk_pragma == [1]
