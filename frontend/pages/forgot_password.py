"""Forgot password page for initiating email recovery."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import forgot_password
from frontend.styles import render_page_header


def render() -> None:
    render_page_header(
        "Forgot Password",
        "Request a single-use password reset link sent to your registered email address.",
    )

    col_main, _ = st.columns([1.4, 1])
    with col_main:
        with st.form("forgot_password_form", clear_on_submit=False):
            email = st.text_input("Email address", placeholder="you@example.com")
            submitted = st.form_submit_button(
                "Send Reset Link", type="primary", use_container_width=True
            )

        if submitted:
            if not email.strip():
                st.error("Please enter your email address.")
            else:
                with st.spinner("Processing password recovery request..."):
                    result = forgot_password(email.strip())
                if result.ok:
                    st.success(
                        result.data.get(
                            "message",
                            "If an account with that email exists, a password reset link has been sent.",
                        )
                    )
                else:
                    st.error(result.error or "Unable to process password reset request.")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Have a reset token?", use_container_width=True):
                st.session_state["active_page"] = "reset-password"
                st.rerun()
        with c2:
            if st.button("Back to Sign In", use_container_width=True):
                st.session_state["active_page"] = "login"
                st.rerun()
