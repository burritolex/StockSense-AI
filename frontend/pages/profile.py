"""Authenticated user profile, password management, and account deletion page."""

from __future__ import annotations

import html
import streamlit as st

from frontend.api_client import change_password, delete_account, refresh_current_user
from frontend.styles import render_page_header


def render() -> None:
    render_page_header(
        "Profile & Account Security",
        "Manage your credentials and review the minimal identity data stored by StockSense AI.",
    )

    if st.session_state.get("current_user") is None:
        refresh_current_user()

    user = st.session_state.get("current_user") or {}
    safe_email = html.escape(str(user.get("email", "Unknown")))
    created_at = html.escape(str(user.get("created_at", "Unknown")))
    verified_badge = (
        '<span class="ss-badge-verified">Verified</span>'
        if user.get("is_verified")
        else '<span class="ss-badge-phase">Unverified</span>'
    )

    st.markdown(
        f"""
        <div class="ss-card">
            <div class="ss-card-title">Account Identity</div>
            <div class="ss-card-body">
                <strong>Registered Email:</strong> {safe_email}<br/>
                <strong>Verification Status:</strong> {verified_badge}<br/>
                <strong>Account Created (UTC):</strong> <code>{created_at}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)

    with col_left:
        with st.form("change_password_form", clear_on_submit=True):
            st.markdown("#### Change Password")
            current_password = st.text_input("Current password", type="password")
            new_password = st.text_input(
                "New password",
                type="password",
                help="Minimum 10 characters with uppercase, lowercase, digit, and special character.",
            )
            confirm_password = st.text_input("Confirm new password", type="password")
            submitted = st.form_submit_button(
                "Update Password", type="primary", use_container_width=True
            )

        if submitted:
            if not current_password or not new_password or not confirm_password:
                st.error("All password fields are required.")
            elif new_password != confirm_password:
                st.error("New password and confirm password do not match.")
            else:
                with st.spinner("Updating password..."):
                    result = change_password(
                        current_password, new_password, confirm_password
                    )
                if result.ok:
                    st.success(result.data.get("message", "Password updated successfully."))
                else:
                    st.error(result.error or "Failed to update password.")

    with col_right:
        with st.form("delete_account_form", clear_on_submit=True):
            st.markdown("#### Delete Account")
            st.caption(
                "Permanently deletes your account, active sessions, and all associated tokens. "
                "This action cannot be undone."
            )
            confirm_check = st.checkbox("I understand my account data will be permanently erased.")
            confirm_phrase = st.text_input(
                "Type DELETE to confirm",
                placeholder="DELETE",
            )
            delete_submitted = st.form_submit_button(
                "Permanently Delete Account", use_container_width=True
            )

        if delete_submitted:
            if not confirm_check or confirm_phrase.strip() != "DELETE":
                st.error("Please check the confirmation box and type DELETE to proceed.")
            else:
                with st.spinner("Deleting account..."):
                    result = delete_account()
                if result.ok:
                    st.session_state["active_page"] = "login"
                    st.session_state["flash_success"] = (
                        "Your account and associated data have been permanently deleted."
                    )
                    st.rerun()
                else:
                    st.error(result.error or "Failed to delete account.")
