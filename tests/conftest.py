"""Pytest fixtures providing isolated test SQLite database and mocked SMTP."""

from __future__ import annotations

import os
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure testing environment is set before importing application modules.
os.environ["APP_ENV"] = "testing"
os.environ["SECRET_KEY"] = "test-secret-key-at-least-32-characters-long"

from backend.config import get_settings
from backend.main import create_app
from backend.rate_limit import rate_limiter
from database.database import create_db_engine, get_db, init_db


@dataclass
class SentEmailCapture:
    verification: list[tuple[str, str]]
    password_reset: list[tuple[str, str]]


@pytest.fixture(autouse=True)
def _reset_rate_limiter_and_settings() -> Generator[None, None, None]:
    rate_limiter.clear_all()
    get_settings.cache_clear()
    yield
    rate_limiter.clear_all()


@pytest.fixture()
def test_db_url(tmp_path: Path) -> str:
    db_file = tmp_path / "test_stocksense.db"
    return f"sqlite:///{db_file.as_posix()}"


@pytest.fixture()
def db_engine(test_db_url: str) -> Generator[Engine, None, None]:
    engine = create_db_engine(test_db_url)
    init_db(target_engine=engine, use_migrations=True)
    yield engine
    engine.dispose()


@pytest.fixture()
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    TestingSessionLocal = sessionmaker(
        bind=db_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def mock_smtp(monkeypatch: pytest.MonkeyPatch) -> SentEmailCapture:
    """Mock SMTP functions so real emails are never sent during tests."""
    captured = SentEmailCapture(verification=[], password_reset=[])

    def _fake_send_verification(recipient_email: str, raw_token: str) -> None:
        captured.verification.append((recipient_email, raw_token))

    def _fake_send_reset(recipient_email: str, raw_token: str) -> None:
        captured.password_reset.append((recipient_email, raw_token))

    def _fake_verify_smtp() -> None:
        return None

    monkeypatch.setattr(
        "backend.auth.service.send_verification_email", _fake_send_verification
    )
    monkeypatch.setattr(
        "backend.auth.service.send_password_reset_email", _fake_send_reset
    )
    monkeypatch.setattr(
        "backend.auth.service.verify_smtp_connection", _fake_verify_smtp
    )
    return captured


@pytest.fixture()
def client(
    db_engine: Engine,
    mock_smtp: SentEmailCapture,
) -> Generator[TestClient, None, None]:
    """FastAPI TestClient wired to an isolated test database and mocked SMTP."""
    TestingSessionLocal = sessionmaker(
        bind=db_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app = create_app()
    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
