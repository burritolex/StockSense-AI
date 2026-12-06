"""FastAPI router exposing authentication and account management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from backend.auth.dependencies import (
    get_client_ip,
    get_current_user,
    require_csrf,
)
from backend.auth.schemas import (
    ChangePasswordRequest,
    ChangePasswordResponse,
    ForgotPasswordRequest,
    LoginRequest,
    LoginResponse,
    MessageResponse,
    RegisterRequest,
    ResendVerificationRequest,
    ResetPasswordRequest,
    UserProfileResponse,
)
from backend.auth.service import (
    DuplicateEmailError,
    EmailNotVerifiedError,
    InvalidCredentialsError,
    InvalidOrExpiredTokenError,
    RateLimitExceededError,
    authenticate_user,
    change_user_password,
    delete_user_account,
    register_user,
    request_password_reset,
    resend_verification_email,
    reset_password_with_token,
    verify_email_token,
)
from backend.config import get_settings
from backend.email.smtp_service import EmailDeliveryError
from backend.security.sessions import invalidate_session
from database.database import get_db
from database.models import User, UserSession

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _set_auth_cookies(response: Response, raw_session_token: str, raw_csrf_token: str) -> None:
    settings = get_settings()
    max_age = settings.SESSION_EXPIRE_HOURS * 3600

    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=raw_session_token,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=raw_csrf_token,
        httponly=False,
        secure=settings.is_production,
        samesite="lax",
        max_age=max_age,
        path="/",
    )


def _clear_auth_cookies(response: Response) -> None:
    settings = get_settings()
    response.delete_cookie(
        key=settings.SESSION_COOKIE_NAME,
        httponly=True,
        secure=settings.is_production,
        samesite="lax",
        path="/",
    )
    response.delete_cookie(
        key=settings.CSRF_COOKIE_NAME,
        httponly=False,
        secure=settings.is_production,
        samesite="lax",
        path="/",
    )


@router.post(
    "/register",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Register a new account and send an email verification link."""
    try:
        register_user(db, payload.email, payload.password)
    except DuplicateEmailError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except EmailDeliveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to send verification email. Please check SMTP configuration and try again.",
        ) from exc

    return MessageResponse(
        message="Registration successful. Please check your email to verify your account."
    )


@router.post(
    "/login",
    response_model=LoginResponse,
    status_code=status.HTTP_200_OK,
)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> LoginResponse:
    """Authenticate a verified user and establish a server-side session."""
    client_ip = get_client_ip(request)
    try:
        user, _session_record, raw_session_token, raw_csrf_token = authenticate_user(
            db, payload.email, payload.password, client_ip
        )
    except RateLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc
    except EmailNotVerifiedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    _set_auth_cookies(response, raw_session_token, raw_csrf_token)
    response.headers["X-CSRF-Token"] = raw_csrf_token
    return LoginResponse(
        message="Login successful.",
        user=UserProfileResponse.model_validate(user),
        csrf_token=raw_csrf_token,
    )


@router.post(
    "/logout",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
)
def logout(
    response: Response,
    current_session: UserSession = Depends(require_csrf),
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Invalidate the active server-side session and clear session cookies."""
    invalidate_session(db, current_session)
    _clear_auth_cookies(response)
    return MessageResponse(message="Logged out successfully.")


@router.get(
    "/verify-email",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
)
def verify_email(
    token: str = Query(..., min_length=1, max_length=512),
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Verify an account using a single-use, time-limited token."""
    try:
        verify_email_token(db, token)
    except InvalidOrExpiredTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return MessageResponse(message="Email verified successfully. You may now log in.")


@router.post(
    "/resend-verification",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
)
def resend_verification(
    payload: ResendVerificationRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Resend an email verification link with rate limiting."""
    client_ip = get_client_ip(request)
    try:
        resend_verification_email(db, payload.email, client_ip)
    except RateLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except EmailDeliveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to send verification email at this time. Please try again later.",
        ) from exc

    return MessageResponse(
        message="If an unverified account exists for this email, a verification link has been sent."
    )


@router.post(
    "/forgot-password",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
)
def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Initiate password recovery without disclosing whether the email is registered."""
    client_ip = get_client_ip(request)
    try:
        request_password_reset(db, payload.email, client_ip)
    except RateLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except EmailDeliveryError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to send password reset email at this time. Please try again later.",
        ) from exc

    return MessageResponse(
        message="If an account with that email exists, a password reset link has been sent."
    )


@router.post(
    "/reset-password",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
)
def reset_password(
    payload: ResetPasswordRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Complete password recovery using a valid single-use reset token."""
    try:
        reset_password_with_token(db, payload.token, payload.new_password)
    except InvalidOrExpiredTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return MessageResponse(
        message="Password has been reset successfully. Please log in with your new password."
    )


@router.get(
    "/me",
    response_model=UserProfileResponse,
    status_code=status.HTTP_200_OK,
)
def get_me(current_user: User = Depends(get_current_user)) -> UserProfileResponse:
    """Return the authenticated user's minimal profile."""
    return UserProfileResponse.model_validate(current_user)


@router.post(
    "/change-password",
    response_model=ChangePasswordResponse,
    status_code=status.HTTP_200_OK,
)
def change_password(
    payload: ChangePasswordRequest,
    response: Response,
    current_session: UserSession = Depends(require_csrf),
    db: Session = Depends(get_db),
) -> ChangePasswordResponse:
    """Change password, rotate the active session + CSRF token, and revoke prior sessions."""
    try:
        _new_session, raw_session_token, raw_csrf_token = change_user_password(
            db=db,
            user=current_session.user,
            current_password=payload.current_password,
            new_password=payload.new_password,
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    _set_auth_cookies(response, raw_session_token, raw_csrf_token)
    response.headers["X-CSRF-Token"] = raw_csrf_token
    return ChangePasswordResponse(
        message="Password updated successfully.",
        csrf_token=raw_csrf_token,
    )


@router.delete(
    "/account",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
)
def delete_account(
    response: Response,
    current_session: UserSession = Depends(require_csrf),
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Permanently delete the authenticated user's account and associated data."""
    delete_user_account(db, current_session.user)
    _clear_auth_cookies(response)
    return MessageResponse(message="Account and associated data permanently deleted.")
