"""FastAPI authentication and CSRF dependencies."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.security.sessions import get_valid_session, verify_csrf_token
from database.database import get_db
from database.models import User, UserSession


def get_client_ip(request: Request) -> str:
    """Extract client IP address for rate limiting."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def get_current_session(
    request: Request,
    db: Session = Depends(get_db),
) -> UserSession:
    """Resolve and validate the current server-side session from the HttpOnly cookie."""
    settings = get_settings()
    raw_session_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    session_record = get_valid_session(db, raw_session_token)
    if session_record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return session_record


def require_csrf(
    request: Request,
    current_session: UserSession = Depends(get_current_session),
) -> UserSession:
    """Enforce session-bound CSRF token verification on state-changing routes."""
    csrf_header = request.headers.get("X-CSRF-Token")
    if not verify_csrf_token(current_session, csrf_header):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token.",
        )
    return current_session


def get_current_user(
    current_session: UserSession = Depends(get_current_session),
) -> User:
    """Return the authenticated and verified User associated with the active session."""
    return current_session.user
