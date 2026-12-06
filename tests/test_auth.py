"""Comprehensive automated tests for Phase 1 authentication and security."""

from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.email.smtp_service import EmailDeliveryError
from backend.security.hashing import hash_password, verify_password
from backend.security.tokens import hash_token
from database.models import (
    EmailVerificationToken,
    PasswordResetToken,
    User,
    UserSession,
    utc_now,
)
from tests.conftest import SentEmailCapture

VALID_PASSWORD = "StockSense!2026Strong"
NEW_PASSWORD = "UpdatedSense!2026Strong"


def _register_and_verify(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    email: str = "analyst@example.com",
    password: str = VALID_PASSWORD,
) -> str:
    reg = client.post(
        "/auth/register",
        json={
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert reg.status_code == 201
    assert mock_smtp.verification
    sent_email, raw_token = mock_smtp.verification[-1]
    assert sent_email == email.strip().lower()

    verify = client.get("/auth/verify-email", params={"token": raw_token})
    assert verify.status_code == 200
    return raw_token


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_argon2id_password_hashing() -> None:
    digest = hash_password(VALID_PASSWORD)
    assert digest.startswith("$argon2id$")
    assert digest != VALID_PASSWORD
    assert verify_password(VALID_PASSWORD, digest) is True
    assert verify_password("WrongPassword!123", digest) is False


def test_successful_registration_hashes_password_and_token(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    resp = client.post(
        "/auth/register",
        json={
            "email": "NewUser@Example.COM",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert resp.status_code == 201
    assert len(mock_smtp.verification) == 1
    sent_email, raw_token = mock_smtp.verification[0]
    assert sent_email == "newuser@example.com"

    user = db_session.scalar(select(User).where(User.email == "newuser@example.com"))
    assert user is not None
    assert user.is_verified is False
    assert user.password_hash.startswith("$argon2id$")
    assert user.password_hash != VALID_PASSWORD

    token_row = db_session.scalar(
        select(EmailVerificationToken).where(EmailVerificationToken.user_id == user.id)
    )
    assert token_row is not None
    assert token_row.token_hash == hash_token(raw_token)
    assert token_row.token_hash != raw_token
    assert token_row.used_at is None


def test_duplicate_email_registration_rejected(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    first = client.post(
        "/auth/register",
        json={
            "email": "dup@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert first.status_code == 201

    second = client.post(
        "/auth/register",
        json={
            "email": "DUP@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert second.status_code == 409


def test_invalid_email_rejected(client: TestClient) -> None:
    resp = client.post(
        "/auth/register",
        json={
            "email": "not-an-email",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert resp.status_code == 422


def test_smtp_failure_on_registration_does_not_fake_success(
    client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken_smtp(_email: str, _token: str) -> None:
        raise EmailDeliveryError("SMTP unreachable")

    monkeypatch.setattr("backend.auth.service.send_verification_email", _broken_smtp)

    resp = client.post(
        "/auth/register",
        json={
            "email": "smtpfail@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert resp.status_code == 503
    assert (
        db_session.scalar(select(User).where(User.email == "smtpfail@example.com"))
        is None
    )


def test_login_before_email_verification_rejected(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    client.post(
        "/auth/register",
        json={
            "email": "unverified@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert len(mock_smtp.verification) == 1

    login_resp = client.post(
        "/auth/login",
        json={"email": "unverified@example.com", "password": VALID_PASSWORD},
    )
    assert login_resp.status_code == 403


def test_valid_login_and_me_endpoint(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="verified@example.com")

    login_resp = client.post(
        "/auth/login",
        json={"email": "verified@example.com", "password": VALID_PASSWORD},
    )
    assert login_resp.status_code == 200
    body = login_resp.json()
    assert body["user"]["email"] == "verified@example.com"
    assert body["user"]["is_verified"] is True
    assert "password_hash" not in body["user"]
    assert body["csrf_token"]

    me_resp = client.get("/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == "verified@example.com"


def test_invalid_login_generic_error_and_rate_limiting(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="ratelimit@example.com")

    for _ in range(5):
        bad = client.post(
            "/auth/login",
            json={"email": "ratelimit@example.com", "password": "WrongPassword!99"},
        )
        assert bad.status_code == 401
        assert bad.json()["detail"] == "Invalid email or password."

    blocked = client.post(
        "/auth/login",
        json={"email": "ratelimit@example.com", "password": VALID_PASSWORD},
    )
    assert blocked.status_code == 429


def test_email_verification_is_single_use(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    raw_token = _register_and_verify(client, mock_smtp, email="singleuse@example.com")
    second_attempt = client.get("/auth/verify-email", params={"token": raw_token})
    assert second_attempt.status_code == 400


def test_expired_verification_token_rejected(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    client.post(
        "/auth/register",
        json={
            "email": "expiredverify@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    _, raw_token = mock_smtp.verification[-1]

    token_row = db_session.scalar(
        select(EmailVerificationToken).where(
            EmailVerificationToken.token_hash == hash_token(raw_token)
        )
    )
    assert token_row is not None
    token_row.expires_at = utc_now() - timedelta(minutes=5)
    db_session.commit()

    resp = client.get("/auth/verify-email", params={"token": raw_token})
    assert resp.status_code == 400


def test_password_reset_flow_and_session_invalidation(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="resetflow@example.com")

    login_resp = client.post(
        "/auth/login",
        json={"email": "resetflow@example.com", "password": VALID_PASSWORD},
    )
    assert login_resp.status_code == 200
    assert client.get("/auth/me").status_code == 200

    # Non-existent email returns same generic 200 response
    unknown_forgot = client.post(
        "/auth/forgot-password", json={"email": "nobody@example.com"}
    )
    assert unknown_forgot.status_code == 200
    assert len(mock_smtp.password_reset) == 0

    forgot_resp = client.post(
        "/auth/forgot-password", json={"email": "resetflow@example.com"}
    )
    assert forgot_resp.status_code == 200
    assert len(mock_smtp.password_reset) == 1
    _, reset_token = mock_smtp.password_reset[0]

    reset_resp = client.post(
        "/auth/reset-password",
        json={
            "token": reset_token,
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert reset_resp.status_code == 200

    # Existing session must be invalidated after password reset
    assert client.get("/auth/me").status_code == 401

    # Token is single-use
    reuse_resp = client.post(
        "/auth/reset-password",
        json={
            "token": reset_token,
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert reuse_resp.status_code == 400

    # Old password fails, new password succeeds
    old_login = client.post(
        "/auth/login",
        json={"email": "resetflow@example.com", "password": VALID_PASSWORD},
    )
    assert old_login.status_code == 401

    new_login = client.post(
        "/auth/login",
        json={"email": "resetflow@example.com", "password": NEW_PASSWORD},
    )
    assert new_login.status_code == 200

    # Confirm reset token stored hashed and marked used
    token_row = db_session.scalar(
        select(PasswordResetToken).where(
            PasswordResetToken.token_hash == hash_token(reset_token)
        )
    )
    assert token_row is not None
    assert token_row.used_at is not None


def test_expired_password_reset_token_rejected(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="expiredreset@example.com")
    client.post("/auth/forgot-password", json={"email": "expiredreset@example.com"})
    _, reset_token = mock_smtp.password_reset[-1]

    token_row = db_session.scalar(
        select(PasswordResetToken).where(
            PasswordResetToken.token_hash == hash_token(reset_token)
        )
    )
    assert token_row is not None
    token_row.expires_at = utc_now() - timedelta(minutes=1)
    db_session.commit()

    resp = client.post(
        "/auth/reset-password",
        json={
            "token": reset_token,
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert resp.status_code == 400


def test_logout_and_session_invalidation(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="logout@example.com")
    login_resp = client.post(
        "/auth/login",
        json={"email": "logout@example.com", "password": VALID_PASSWORD},
    )
    csrf_token = login_resp.json()["csrf_token"]
    session_cookie = client.cookies.get("stocksense_session")
    assert session_cookie

    # Logout without CSRF fails
    no_csrf_logout = client.post("/auth/logout")
    assert no_csrf_logout.status_code == 403

    logout_resp = client.post("/auth/logout", headers={"X-CSRF-Token": csrf_token})
    assert logout_resp.status_code == 200

    # Cookie jar cleared and server-side session revoked
    assert client.get("/auth/me").status_code == 401

    # Replaying old session cookie manually also fails
    client.cookies.set("stocksense_session", session_cookie)
    replay_resp = client.get("/auth/me")
    assert replay_resp.status_code == 401

    session_row = db_session.scalar(
        select(UserSession).where(
            UserSession.session_token_hash == hash_token(session_cookie)
        )
    )
    assert session_row is not None
    assert session_row.revoked_at is not None


def test_expired_session_rejected(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="expiredsession@example.com")
    login_resp = client.post(
        "/auth/login",
        json={"email": "expiredsession@example.com", "password": VALID_PASSWORD},
    )
    assert login_resp.status_code == 200
    session_cookie = client.cookies.get("stocksense_session")
    assert session_cookie

    session_row = db_session.scalar(
        select(UserSession).where(
            UserSession.session_token_hash == hash_token(session_cookie)
        )
    )
    assert session_row is not None
    session_row.expires_at = utc_now() - timedelta(minutes=1)
    db_session.commit()

    assert client.get("/auth/me").status_code == 401


def test_resend_verification_and_rate_limiting(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    client.post(
        "/auth/register",
        json={
            "email": "resend@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )
    assert len(mock_smtp.verification) == 1

    for _ in range(3):
        resp = client.post(
            "/auth/resend-verification", json={"email": "resend@example.com"}
        )
        assert resp.status_code == 200

    assert len(mock_smtp.verification) == 4
    latest_token = mock_smtp.verification[-1][1]

    limited = client.post(
        "/auth/resend-verification", json={"email": "resend@example.com"}
    )
    assert limited.status_code == 429

    # Latest resent token verifies cleanly
    verify_resp = client.get("/auth/verify-email", params={"token": latest_token})
    assert verify_resp.status_code == 200


def test_change_password_success_and_wrong_current_password(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    from backend.security.sessions import create_session

    _register_and_verify(client, mock_smtp, email="changepw@example.com")
    user = db_session.scalar(select(User).where(User.email == "changepw@example.com"))
    assert user is not None

    # Create an independent active session to verify it is revoked upon password change
    _, other_session_token, _ = create_session(db_session, user.id)

    login_resp = client.post(
        "/auth/login",
        json={"email": "changepw@example.com", "password": VALID_PASSWORD},
    )
    old_csrf_token = login_resp.json()["csrf_token"]
    old_session_cookie = client.cookies.get("stocksense_session")
    assert old_session_cookie

    wrong_resp = client.post(
        "/auth/change-password",
        headers={"X-CSRF-Token": old_csrf_token},
        json={
            "current_password": "WrongCurrent!2026",
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert wrong_resp.status_code == 401

    ok_resp = client.post(
        "/auth/change-password",
        headers={"X-CSRF-Token": old_csrf_token},
        json={
            "current_password": VALID_PASSWORD,
            "new_password": NEW_PASSWORD,
            "confirm_password": NEW_PASSWORD,
        },
    )
    assert ok_resp.status_code == 200
    rotated_csrf_token = ok_resp.json()["csrf_token"]
    assert rotated_csrf_token
    assert rotated_csrf_token != old_csrf_token
    assert ok_resp.headers.get("X-CSRF-Token") == rotated_csrf_token

    rotated_session_cookie = client.cookies.get("stocksense_session")
    assert rotated_session_cookie
    assert rotated_session_cookie != old_session_cookie

    # Rotated session remains authenticated
    assert client.get("/auth/me").status_code == 200

    # Old CSRF token cannot authorize state-changing requests on the rotated session
    stale_csrf_logout = client.post(
        "/auth/logout", headers={"X-CSRF-Token": old_csrf_token}
    )
    assert stale_csrf_logout.status_code == 403

    # Old session cookie and other active sessions are revoked
    client.cookies.set("stocksense_session", old_session_cookie)
    assert client.get("/auth/me").status_code == 401

    client.cookies.set("stocksense_session", other_session_token)
    assert client.get("/auth/me").status_code == 401

    # Restore rotated session cookie, logout using rotated CSRF token, and log in with new password
    client.cookies.set("stocksense_session", rotated_session_cookie)
    assert (
        client.post(
            "/auth/logout", headers={"X-CSRF-Token": rotated_csrf_token}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/auth/login",
            json={"email": "changepw@example.com", "password": NEW_PASSWORD},
        ).status_code
        == 200
    )


def test_unauthorized_access_to_protected_endpoints(client: TestClient) -> None:
    assert client.get("/auth/me").status_code == 401
    assert client.post("/auth/logout").status_code == 401
    assert (
        client.post(
            "/auth/change-password",
            json={
                "current_password": VALID_PASSWORD,
                "new_password": NEW_PASSWORD,
                "confirm_password": NEW_PASSWORD,
            },
        ).status_code
        == 401
    )
    assert client.delete("/auth/account").status_code == 401


def test_account_deletion_removes_user_and_invalidates_session(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
) -> None:
    _register_and_verify(client, mock_smtp, email="delete@example.com")
    login_resp = client.post(
        "/auth/login",
        json={"email": "delete@example.com", "password": VALID_PASSWORD},
    )
    csrf_token = login_resp.json()["csrf_token"]

    del_resp = client.delete("/auth/account", headers={"X-CSRF-Token": csrf_token})
    assert del_resp.status_code == 200

    assert client.get("/auth/me").status_code == 401
    assert (
        db_session.scalar(select(User).where(User.email == "delete@example.com"))
        is None
    )
    assert db_session.scalar(select(UserSession)) is None


def test_smtp_starttls_used_on_port_587(monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl
    from backend.config import Settings, get_settings
    from backend.email.smtp_service import send_email

    calls: list[str] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 15) -> None:
            assert timeout == 30
            calls.append(f"init:{host}:{port}")

        def ehlo(self) -> None:
            calls.append("ehlo")

        def starttls(self, context: object = None) -> None:
            assert isinstance(context, ssl.SSLContext)
            calls.append("starttls")

        def login(self, user: str, password: str) -> None:
            calls.append(f"login:{user}")

        def send_message(self, msg: object) -> None:
            calls.append("send")

        def quit(self) -> None:
            calls.append("quit")

    class FailingSSL:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("Port 587 with SMTP_USE_SSL=False must not use SMTP_SSL")

    gmail_settings = Settings(
        _env_file=None,
        APP_ENV="testing",
        SECRET_KEY="test-secret-key-at-least-32-characters-long",
        SMTP_HOST="smtp.gmail.com",
        SMTP_PORT=587,
        SMTP_USERNAME="user@gmail.com",
        SMTP_PASSWORD="app-password-value",
        SMTP_FROM_EMAIL="user@gmail.com",
        SMTP_USE_TLS=True,
        SMTP_USE_SSL=False,
    )
    monkeypatch.setattr("backend.email.smtp_service.get_settings", lambda: gmail_settings)
    monkeypatch.setattr("backend.email.smtp_service.smtplib.SMTP", FakeSMTP)
    monkeypatch.setattr("backend.email.smtp_service.smtplib.SMTP_SSL", FailingSSL)

    send_email("recipient@example.com", "Subject", "Plain", "<p>HTML</p>")
    assert calls == [
        "init:smtp.gmail.com:587",
        "ehlo",
        "starttls",
        "ehlo",
        "login:user@gmail.com",
        "send",
        "quit",
    ]
    get_settings.cache_clear()


def test_smtp_ssl_used_on_port_465(monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl
    from backend.config import Settings, get_settings
    from backend.email.smtp_service import send_email

    calls: list[str] = []

    class FakeSMTPSSL:
        def __init__(
            self, host: str, port: int, timeout: int = 15, context: object = None
        ) -> None:
            assert isinstance(context, ssl.SSLContext)
            calls.append(f"ssl_init:{host}:{port}")

        def ehlo(self) -> None:
            calls.append("ehlo")

        def login(self, user: str, password: str) -> None:
            calls.append("login")

        def send_message(self, msg: object) -> None:
            calls.append("send")

        def quit(self) -> None:
            calls.append("quit")

    ssl_settings = Settings(
        _env_file=None,
        APP_ENV="testing",
        SECRET_KEY="test-secret-key-at-least-32-characters-long",
        SMTP_HOST="smtp.gmail.com",
        SMTP_PORT=465,
        SMTP_USERNAME="user@gmail.com",
        SMTP_PASSWORD="app-password-value",
        SMTP_FROM_EMAIL="user@gmail.com",
        SMTP_USE_TLS=False,
        SMTP_USE_SSL=True,
    )
    monkeypatch.setattr("backend.email.smtp_service.get_settings", lambda: ssl_settings)
    monkeypatch.setattr("backend.email.smtp_service.smtplib.SMTP_SSL", FakeSMTPSSL)

    send_email("recipient@example.com", "Subject", "Plain", "<p>HTML</p>")
    assert calls == ["ssl_init:smtp.gmail.com:465", "ehlo", "login", "send", "quit"]
    get_settings.cache_clear()


def test_smtp_disconnect_stage_diagnostics_safe(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import smtplib
    from backend.config import Settings, get_settings
    from backend.email.smtp_service import send_email

    secret_pw = "super-secret-app-pw"
    secret_body = "secret-verification-token-xyz"

    class DisconnectOnLoginSMTP:
        def __init__(self, host: str, port: int, timeout: int = 15) -> None:
            pass

        def ehlo(self) -> None:
            pass

        def starttls(self, context: object = None) -> None:
            pass

        def login(self, user: str, password: str) -> None:
            raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")

        def quit(self) -> None:
            raise smtplib.SMTPServerDisconnected("Already closed")

        def close(self) -> None:
            pass

    gmail_settings = Settings(
        _env_file=None,
        APP_ENV="testing",
        SECRET_KEY="test-secret-key-at-least-32-characters-long",
        SMTP_HOST="smtp.gmail.com",
        SMTP_PORT=587,
        SMTP_USERNAME="user@gmail.com",
        SMTP_PASSWORD=secret_pw,
        SMTP_FROM_EMAIL="user@gmail.com",
        SMTP_USE_TLS=True,
        SMTP_USE_SSL=False,
    )
    monkeypatch.setattr("backend.email.smtp_service.get_settings", lambda: gmail_settings)
    monkeypatch.setattr("backend.email.smtp_service.smtplib.SMTP", DisconnectOnLoginSMTP)

    with caplog.at_level("ERROR"):
        with pytest.raises(EmailDeliveryError) as exc_info:
            send_email("recipient@example.com", "Verify", secret_body, f"<p>{secret_body}</p>")

    assert "authentication" in str(exc_info.value).lower()
    assert "stage 'authentication'" in caplog.text
    assert secret_pw not in caplog.text
    assert secret_body not in caplog.text
    assert "user@gmail.com" not in caplog.text
    get_settings.cache_clear()


def test_smtp_tls_and_ssl_conflict_rejected() -> None:
    from pydantic import ValidationError
    from backend.config import Settings

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            APP_ENV="testing",
            SECRET_KEY="test-secret-key-at-least-32-characters-long",
            SMTP_USE_TLS=True,
            SMTP_USE_SSL=True,
        )


def test_smtp_failure_on_forgot_password_and_resend_returns_safe_503(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_and_verify(client, mock_smtp, email="smtpdown@example.com")

    def _broken_reset(_email: str, _token: str) -> None:
        raise EmailDeliveryError("Failed to deliver email via SMTP.")

    monkeypatch.setattr("backend.auth.service.send_password_reset_email", _broken_reset)
    forgot_resp = client.post(
        "/auth/forgot-password", json={"email": "smtpdown@example.com"}
    )
    assert forgot_resp.status_code == 503
    assert "smtp" in forgot_resp.json()["detail"].lower() or "email" in forgot_resp.json()["detail"].lower()

    # Unverified account resend failure also returns safe 503
    client.post(
        "/auth/register",
        json={
            "email": "unverified2@example.com",
            "password": VALID_PASSWORD,
            "confirm_password": VALID_PASSWORD,
        },
    )

    def _broken_verify(_email: str, _token: str) -> None:
        raise EmailDeliveryError("Failed to deliver email via SMTP.")

    monkeypatch.setattr("backend.auth.service.send_verification_email", _broken_verify)
    resend_resp = client.post(
        "/auth/resend-verification", json={"email": "unverified2@example.com"}
    )
    assert resend_resp.status_code == 503


def test_forgot_password_smtp_unavailable_does_not_enumerate_email(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_and_verify(client, mock_smtp, email="registered@example.com")

    def _smtp_down(*_args: object, **_kwargs: object) -> None:
        raise EmailDeliveryError("Failed to deliver email via SMTP during connect.")

    monkeypatch.setattr("backend.auth.service.verify_smtp_connection", _smtp_down)
    monkeypatch.setattr("backend.auth.service.send_password_reset_email", _smtp_down)

    known_resp = client.post(
        "/auth/forgot-password", json={"email": "registered@example.com"}
    )
    unknown_resp = client.post(
        "/auth/forgot-password", json={"email": "notregistered@example.com"}
    )

    assert known_resp.status_code == 503
    assert unknown_resp.status_code == 503
    assert known_resp.json() == unknown_resp.json()


def test_loopback_streamlit_users_do_not_lock_each_other_out(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_and_verify(client, mock_smtp, email="usera@example.com")
    _register_and_verify(client, mock_smtp, email="userb@example.com")

    monkeypatch.setattr("backend.auth.routes.get_client_ip", lambda _req: "127.0.0.1")

    for _ in range(5):
        resp = client.post(
            "/auth/login",
            json={"email": "usera@example.com", "password": "WrongPassword!99"},
        )
        assert resp.status_code == 401

    # User A is locked out by per-account limit
    blocked_a = client.post(
        "/auth/login",
        json={"email": "usera@example.com", "password": VALID_PASSWORD},
    )
    assert blocked_a.status_code == 429

    # User B on the same 127.0.0.1 Streamlit loopback IP is NOT locked out
    ok_b = client.post(
        "/auth/login",
        json={"email": "userb@example.com", "password": VALID_PASSWORD},
    )
    assert ok_b.status_code == 200

    # Per-account rate limit still protects User B independently
    for _ in range(5):
        resp = client.post(
            "/auth/login",
            json={"email": "userb@example.com", "password": "WrongPassword!99"},
        )
        assert resp.status_code == 401
    blocked_b = client.post(
        "/auth/login",
        json={"email": "userb@example.com", "password": VALID_PASSWORD},
    )
    assert blocked_b.status_code == 429


def test_non_loopback_ip_rate_limit_and_untrusted_forwarded_headers(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_and_verify(client, mock_smtp, email="victim@example.com")
    monkeypatch.setattr("backend.auth.routes.get_client_ip", lambda _req: "203.0.113.10")

    for idx in range(5):
        resp = client.post(
            "/auth/login",
            headers={
                "X-Forwarded-For": f"198.51.100.{idx + 1}",
                "X-Real-IP": f"198.51.100.{idx + 1}",
            },
            json={"email": f"spray{idx}@example.com", "password": "WrongPassword!99"},
        )
        assert resp.status_code == 401

    # Spoofed forwarded headers must not bypass the non-loopback IP throttle
    blocked = client.post(
        "/auth/login",
        headers={"X-Forwarded-For": "198.51.100.99", "X-Real-IP": "198.51.100.99"},
        json={"email": "victim@example.com", "password": VALID_PASSWORD},
    )
    assert blocked.status_code == 429


def test_rate_limiter_expired_bucket_cleanup_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from backend.rate_limit import SlidingWindowRateLimiter

    limiter = SlidingWindowRateLimiter()
    fake_now = [1000.0]
    monkeypatch.setattr("backend.rate_limit.time.monotonic", lambda: fake_now[0])

    # is_limited must not allocate buckets on cold keys
    assert limiter.is_limited("nonexistent", max_attempts=5, window_seconds=60) == (False, 0)
    assert limiter.active_bucket_count() == 0

    for i in range(10):
        limiter.record(f"stale:{i}", window_seconds=10)
    assert limiter.active_bucket_count() == 10

    # Advance past expiry and verify manual and automatic sweep clean up buckets
    fake_now[0] += 15.0
    removed = limiter.sweep_expired()
    assert removed == 10
    assert limiter.active_bucket_count() == 0

    # Trigger automatic periodic sweep (_CLEANUP_INTERVAL = 128)
    limiter.record("old-key", window_seconds=5)
    fake_now[0] += 10.0
    for idx in range(limiter._CLEANUP_INTERVAL):
        limiter.is_limited(f"probe:{idx}", max_attempts=5, window_seconds=5)
    assert limiter.active_bucket_count() == 0

    # Concurrent threads must enforce exact max_attempts without races
    def _attempt(_i: int) -> bool:
        allowed, _ = limiter.check_and_record("concurrent-key", max_attempts=5, window_seconds=60)
        return allowed

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_attempt, range(20)))
    assert sum(results) == 5


def test_dev_email_link_logged_only_after_successful_delivery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    from pathlib import Path
    from backend.config import Settings, get_settings
    from backend.email.smtp_service import (
        _record_dev_link,
        send_password_reset_email,
        send_verification_email,
    )

    work_dir = Path(str(tmp_path))
    monkeypatch.chdir(work_dir)

    dev_settings = Settings(
        _env_file=None,
        APP_ENV="development",
        SECRET_KEY="dev-test-secret-key-at-least-32-chars",
        SMTP_HOST="smtp.gmail.com",
        SMTP_PORT=587,
        SMTP_FROM_EMAIL="dev@example.com",
        DEV_LOG_EMAIL_LINKS=True,
    )
    monkeypatch.setattr("backend.email.smtp_service.get_settings", lambda: dev_settings)

    def _fail_send(*_args: object, **_kwargs: object) -> None:
        raise EmailDeliveryError("SMTP failed")

    monkeypatch.setattr("backend.email.smtp_service.send_email", _fail_send)
    with pytest.raises(EmailDeliveryError):
        send_verification_email("user@example.com", "dead-verify-token")
    with pytest.raises(EmailDeliveryError):
        send_password_reset_email("user@example.com", "dead-reset-token")

    log_file = work_dir / "logs" / "dev_email_links.log"
    assert not log_file.exists()

    monkeypatch.setattr("backend.email.smtp_service.send_email", lambda *_a, **_k: None)
    send_verification_email("user@example.com", "live-verify-token")
    send_password_reset_email("user@example.com", "live-reset-token")

    assert log_file.exists()
    contents = log_file.read_text(encoding="utf-8")
    assert "live-verify-token" in contents
    assert "live-reset-token" in contents

    # Production settings force DEV_LOG_EMAIL_LINKS=False and never log
    prod_settings = Settings(
        _env_file=None,
        APP_ENV="production",
        SECRET_KEY="prod-secret-key-at-least-32-characters-long",
        SMTP_HOST="smtp.gmail.com",
        SMTP_PORT=587,
        SMTP_FROM_EMAIL="prod@example.com",
        DEV_LOG_EMAIL_LINKS=True,
    )
    assert prod_settings.DEV_LOG_EMAIL_LINKS is False
    monkeypatch.setattr("backend.email.smtp_service.get_settings", lambda: prod_settings)
    _record_dev_link("verify-email", "prod@example.com", "https://example.com/?token=prod")
    assert "prod@example.com" not in log_file.read_text(encoding="utf-8")
    get_settings.cache_clear()


def test_reset_password_ui_preserves_token_on_validation_error_and_clears_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest
    from frontend.api_client import ApiResult

    def _run_reset_page() -> None:
        from frontend.pages import reset_password

        reset_password.render()

    calls: list[tuple[str, str, str]] = []

    def _fake_reset_password(token: str, new_pw: str, confirm_pw: str) -> ApiResult:
        calls.append((token, new_pw, confirm_pw))
        return ApiResult(ok=True, status_code=200, data={"message": "Password reset successfully."})

    monkeypatch.setattr("frontend.pages.reset_password.reset_password", _fake_reset_password)

    at = AppTest.from_function(_run_reset_page)
    at.run()

    # Submit mismatched passwords with a manually entered reset token
    at.text_input(key="reset_token_input").input("manual-reset-token-123")
    at.text_input[1].input("StrongPass!2026")
    at.text_input[2].input("MismatchPass!2026")
    at.button[0].click().run()

    assert len(calls) == 0
    assert any("do not match" in err.value for err in at.error)
    assert at.text_input(key="reset_token_input").value == "manual-reset-token-123"

    # Now submit matching valid passwords and confirm token state is cleared on success
    at.text_input[1].input("StrongPass!2026")
    at.text_input[2].input("StrongPass!2026")
    at.button[0].click().run()

    assert calls == [("manual-reset-token-123", "StrongPass!2026", "StrongPass!2026")]
    assert any("Password reset successfully" in s.value for s in at.success)
    assert "reset_token_input" not in at.session_state
    assert "pending_reset_token" not in at.session_state
