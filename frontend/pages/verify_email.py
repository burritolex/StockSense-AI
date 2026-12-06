"""Email verification status and resend verification page."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import resend_verification, verify_email
from frontend.styles import render_page_header


def render() -> None:
    render_page_header(
        "Email Verification",
        "Verify your email address to activate login access.",
    )

    col_main, _ = st.columns([1.4, 1])
    with col_main:
        pending_token = st.session_state.pop("pending_verify_token", None)
        if pending_token:
            with st.spinner("Verifying your email token..."):
                result = verify_email(pending_token)
            if result.ok:
                st.success(result.data.get("message", "Email verified successfully."))
            else:
                st.error(result.error or "Email verification failed.")

        with st.form("verify_token_form", clear_on_submit=True):
            st.markdown("#### Verify with Token")
            token_input = st.text_input(
                "Verification token",
                placeholder="Paste verification token from your email link",
            )
            verify_submitted = st.form_submit_button(
                "Verify Email", type="primary", use_container_width=True
            )

        if verify_submitted:
            if not token_input.strip():
                st.error("Please enter a verification token.")
            else:
                with st.spinner("Verifying token..."):
                    result = verify_email(token_input.strip())
                if result.ok:
                    st.success(result.data.get("message", "Email verified successfully."))
                else:
                    st.error(result.error or "Verification failed.")

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        with st.form("resend_verification_form", clear_on_submit=False):
            st.markdown("#### Resend Verification Email")
            resend_email = st.text_input("Registered email address", placeholder="you@example.com")
            resend_submitted = st.form_submit_button(
                "Resend Verification Link", use_container_width=True
            )

        if resend_submitted:
            if not resend_email.strip():
                st.error("Please enter your email address.")
            else:
                with st.spinner("Requesting verification email..."):
                    result = resend_verification(resend_email.strip())
                if result.ok:
                    st.success(
                        result.data.get(
                            "message",
                            "If an unverified account exists for this email, a verification link has been sent.",
                        )
                    )
                else:
                    st.error(result.error or "Could not resend verification email.")

        if st.button("Back to Sign In", use_container_width=True):
            st.session_state["active_page"] = "login"
            st.rerun()
