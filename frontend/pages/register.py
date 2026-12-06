"""Registration page for StockSense AI."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import register_user
from frontend.styles import render_page_header


def render() -> None:
    render_page_header(
        "Create your StockSense AI account",
        "Minimal data collection: only your verified email address and Argon2id-hashed password are stored.",
    )

    col_main, _ = st.columns([1.4, 1])
    with col_main:
        with st.form("register_form", clear_on_submit=False):
            email = st.text_input("Email address", placeholder="you@example.com")
            password = st.text_input(
                "Password",
                type="password",
                placeholder="At least 10 characters",
                help="Minimum 10 characters with uppercase, lowercase, number, and special character.",
            )
            confirm_password = st.text_input(
                "Confirm password",
                type="password",
                placeholder="Re-enter your password",
            )
            submitted = st.form_submit_button(
                "Create Account", type="primary", use_container_width=True
            )

        st.caption(
            "Password requirements: 10+ characters, uppercase, lowercase, digit, and special character."
        )

        if submitted:
            if not email.strip() or not password or not confirm_password:
                st.error("All fields are required.")
            elif password != confirm_password:
                st.error("Password and confirm password do not match.")
            else:
                with st.spinner("Creating account and sending verification email..."):
                    result = register_user(email.strip(), password, confirm_password)
                if result.ok:
                    st.success(
                        result.data.get(
                            "message",
                            "Registration successful. Please verify your email before logging in.",
                        )
                    )
                else:
                    st.error(result.error or "Registration failed.")

        if st.button("Already have an account? Sign in", use_container_width=True):
            st.session_state["active_page"] = "login"
            st.rerun()
