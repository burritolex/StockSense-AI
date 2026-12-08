"""Server-side HTTP client connecting the Streamlit server to the FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


@dataclass
class ApiResult:
    ok: bool
    status_code: int
    data: dict[str, Any]
    error: str | None = None


def _get_http_client() -> httpx.Client:
    """Return per-Streamlit-session httpx.Client stored strictly on the Streamlit server."""
    if "api_http_client" not in st.session_state:
        st.session_state["api_http_client"] = httpx.Client(
            base_url=BACKEND_URL,
            timeout=15.0,
            follow_redirects=False,
        )
    return st.session_state["api_http_client"]


def _extract_error(response: httpx.Response) -> str:
    """Extract clean user-facing error message from FastAPI JSON response."""
    try:
        payload = response.json()
    except ValueError:
        return f"Request failed with status {response.status_code}."

    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list) and detail:
        messages = []
        for item in detail:
            if isinstance(item, dict) and "msg" in item:
                msg = str(item["msg"])
                if msg.startswith("Value error, "):
                    msg = msg[len("Value error, "):]
                messages.append(msg)
        if messages:
            return " ".join(messages)
    return payload.get("message") or f"Request failed with status {response.status_code}."


def _request(
    method: str,
    path: str,
    *,
    json: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    include_csrf: bool = False,
) -> ApiResult:
    client = _get_http_client()
    headers: dict[str, str] = {}
    if include_csrf and st.session_state.get("csrf_token"):
        headers["X-CSRF-Token"] = str(st.session_state["csrf_token"])

    try:
        response = client.request(
            method=method,
            url=path,
            json=json,
            params=params,
            headers=headers,
        )
    except httpx.RequestError:
        return ApiResult(
            ok=False,
            status_code=0,
            data={},
            error="Unable to reach the StockSense AI backend service. Ensure FastAPI is running.",
        )

    if 200 <= response.status_code < 300:
        try:
            data = response.json()
        except ValueError:
            data = {}
        return ApiResult(ok=True, status_code=response.status_code, data=data)

    return ApiResult(
        ok=False,
        status_code=response.status_code,
        data={},
        error=_extract_error(response),
    )


def clear_auth_state() -> None:
    """Clear authenticated user, CSRF token, and server-side HTTP cookie jar."""
    if "api_http_client" in st.session_state:
        st.session_state["api_http_client"].cookies.clear()
    st.session_state["authenticated"] = False
    st.session_state["current_user"] = None
    st.session_state["csrf_token"] = None


def check_health() -> bool:
    """Return True if the FastAPI backend /health endpoint responds OK."""
    result = _request("GET", "/health")
    return result.ok and result.data.get("status") == "ok"


def refresh_current_user() -> bool:
    """Verify current server-side session against GET /auth/me."""
    result = _request("GET", "/auth/me")
    if result.ok:
        st.session_state["authenticated"] = True
        st.session_state["current_user"] = result.data
        return True
    clear_auth_state()
    return False


def register_user(email: str, password: str, confirm_password: str) -> ApiResult:
    return _request(
        "POST",
        "/auth/register",
        json={
            "email": email,
            "password": password,
            "confirm_password": confirm_password,
        },
    )


def login_user(email: str, password: str) -> ApiResult:
    result = _request(
        "POST",
        "/auth/login",
        json={"email": email, "password": password},
    )
    if result.ok:
        st.session_state["authenticated"] = True
        st.session_state["current_user"] = result.data.get("user")
        st.session_state["csrf_token"] = result.data.get("csrf_token")
    return result


def logout_user() -> ApiResult:
    result = _request("POST", "/auth/logout", include_csrf=True)
    clear_auth_state()
    return result


def verify_email(token: str) -> ApiResult:
    return _request("GET", "/auth/verify-email", params={"token": token})


def resend_verification(email: str) -> ApiResult:
    return _request("POST", "/auth/resend-verification", json={"email": email})


def forgot_password(email: str) -> ApiResult:
    return _request("POST", "/auth/forgot-password", json={"email": email})


def reset_password(token: str, new_password: str, confirm_password: str) -> ApiResult:
    return _request(
        "POST",
        "/auth/reset-password",
        json={
            "token": token,
            "new_password": new_password,
            "confirm_password": confirm_password,
        },
    )


def change_password(
    current_password: str, new_password: str, confirm_password: str
) -> ApiResult:
    result = _request(
        "POST",
        "/auth/change-password",
        json={
            "current_password": current_password,
            "new_password": new_password,
            "confirm_password": confirm_password,
        },
        include_csrf=True,
    )
    if result.ok and result.data.get("csrf_token"):
        st.session_state["csrf_token"] = result.data["csrf_token"]
    return result


def delete_account() -> ApiResult:
    result = _request("DELETE", "/auth/account", include_csrf=True)
    if result.ok:
        clear_auth_state()
    return result


def get_prediction_availability(symbol: str, exchange: str | None = None) -> ApiResult:
    """Check whether a trained LSTM model and fresh DB data exist for an NSE/BSE stock."""
    safe_symbol = quote(symbol.strip(), safe="")
    params = {"exchange": exchange} if exchange else None
    return _request("GET", f"/predictions/availability/{safe_symbol}", params=params)


def request_stock_prediction(symbol: str, exchange: str | None = None) -> ApiResult:
    """Request a next-trading-session LSTM closing price prediction via POST /predictions."""
    payload: dict[str, Any] = {"symbol": symbol.strip()}
    if exchange:
        payload["exchange"] = exchange
    return _request("POST", "/predictions", json=payload, include_csrf=True)
