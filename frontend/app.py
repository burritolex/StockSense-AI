"""Main Streamlit router and entrypoint for StockSense AI."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is importable when launched via `streamlit run frontend/app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from frontend.api_client import refresh_current_user
from frontend.components.sidebar import render_sidebar
from frontend.pages import (
    dashboard,
    forgot_password,
    login,
    profile,
    register,
    reset_password,
    verify_email,
)
from frontend.styles import inject_styles

st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

UNAUTHENTICATED_PAGES = {
    "login": login.render,
    "register": register.render,
    "verify-email": verify_email.render,
    "forgot-password": forgot_password.render,
    "reset-password": reset_password.render,
}

AUTHENTICATED_PAGES = {
    "dashboard": dashboard.render,
    "profile": profile.render,
}


def _handle_query_params() -> None:
    """Route incoming email verification/reset links and immediately scrub token params."""
    params = st.query_params
    target_page = params.get("page")
    token = params.get("token")

    if target_page in ("verify-email", "reset-password"):
        st.session_state["active_page"] = target_page
        if token:
            if target_page == "verify-email":
                st.session_state["pending_verify_token"] = str(token)
            else:
                st.session_state["pending_reset_token"] = str(token)
        st.query_params.clear()


def main() -> None:
    inject_styles()

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "login"

    _handle_query_params()

    if st.session_state.get("authenticated"):
        refresh_current_user()

    is_authenticated = bool(st.session_state.get("authenticated"))
    active_page = st.session_state.get("active_page", "login")

    if is_authenticated and active_page not in AUTHENTICATED_PAGES:
        active_page = "dashboard"
        st.session_state["active_page"] = active_page
    elif not is_authenticated and active_page not in UNAUTHENTICATED_PAGES:
        active_page = "login"
        st.session_state["active_page"] = active_page

    render_sidebar()

    flash_success = st.session_state.pop("flash_success", None)
    if flash_success:
        st.success(flash_success)

    if is_authenticated:
        AUTHENTICATED_PAGES[active_page]()
    else:
        UNAUTHENTICATED_PAGES[active_page]()


if __name__ == "__main__":
    main()
