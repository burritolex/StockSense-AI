"""Password reset page for completing email-based recovery."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import reset_password
from frontend.styles import render_page_header


def render() -> None:
    render_page_header(
        "Reset Password",
        "Enter your reset token and choose a strong new password.",
    )

    col_main, _ = st.columns([1.4, 1])
    with col_main:
        default_token = st.session_state.get("pending_reset_token", "")

        with st.form("reset_password_form", clear_on_submit=False):
            token = st.text_input(
                "Reset token",
                value=default_token,
                key="reset_token_input",
                placeholder="Paste the reset token from your email",
            )
            new_password = st.text_input(
                "New password",
                type="password",
                placeholder="At least 10 characters",
            )
            confirm_password = st.text_input(
                "Confirm new password",
                type="password",
                placeholder="Re-enter your new password",
            )
            submitted = st.form_submit_button(
                "Update Password", type="primary", use_container_width=True
            )

        st.caption(
            "Password requirements: 10+ characters, uppercase, lowercase, digit, and special character."
        )

        if submitted:
            if not token.strip() or not new_password or not confirm_password:
                st.error("All fields are required.")
            elif new_password != confirm_password:
                st.error("New password and confirm password do not match.")
            else:
                with st.spinner("Resetting password..."):
                    result = reset_password(token.strip(), new_password, confirm_password)
                if result.ok:
                    st.session_state.pop("pending_reset_token", None)
                    st.session_state.pop("reset_token_input", None)
                    st.success(result.data.get("message", "Password reset successfully."))
                else:
                    st.error(result.error or "Password reset failed.")

        if st.button("Back to Sign In", use_container_width=True):
            st.session_state["active_page"] = "login"
            st.rerun()
