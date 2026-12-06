"""Login page for StockSense AI."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import login_user
from frontend.styles import render_page_header


def render() -> None:
    render_page_header(
        "Sign in to StockSense AI",
        "Access your verified workspace securely with server-managed sessions.",
    )

    col_main, _ = st.columns([1.4, 1])
    with col_main:
        with st.form("login_form", clear_on_submit=False):
            email = st.text_input("Email address", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

        if submitted:
            if not email.strip() or not password:
                st.error("Please enter both your email address and password.")
            else:
                with st.spinner("Authenticating..."):
                    result = login_user(email.strip(), password)
                if result.ok:
                    st.session_state["active_page"] = "dashboard"
                    st.rerun()
                else:
                    st.error(result.error or "Authentication failed.")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Create account", use_container_width=True):
                st.session_state["active_page"] = "register"
                st.rerun()
        with c2:
            if st.button("Forgot password?", use_container_width=True):
                st.session_state["active_page"] = "forgot-password"
                st.rerun()
        with c3:
            if st.button("Verify email", use_container_width=True):
                st.session_state["active_page"] = "verify-email"
                st.rerun()
