"""Sidebar navigation component handling authenticated and unauthenticated states."""

from __future__ import annotations

import html
import streamlit as st

from frontend.api_client import check_health, logout_user

UNAUTHENTICATED_NAV = {
    "login": "Login",
    "register": "Create Account",
    "verify-email": "Email Verification",
    "forgot-password": "Forgot Password",
    "reset-password": "Reset Password",
}

AUTHENTICATED_NAV = {
    "dashboard": "Dashboard",
    "profile": "Profile & Security",
}


def render_sidebar() -> None:
    """Render the StockSense AI navigation sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="ss-brand-header">
                <p class="ss-brand-title">StockSense <span class="ss-brand-accent">AI</span></p>
                <div class="ss-brand-sub">Quantitative Forecasting Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        is_authenticated = bool(st.session_state.get("authenticated"))
        current_page = st.session_state.get("active_page", "login")

        if is_authenticated:
            user = st.session_state.get("current_user") or {}
            email = html.escape(str(user.get("email", "")))
            st.markdown(
                f"""
                <div class="ss-card" style="padding:0.9rem 1rem;margin-bottom:1rem;">
                    <div style="font-size:0.72rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;">
                        Signed In As
                    </div>
                    <div style="font-size:0.88rem;font-weight:600;color:#F8FAFC;margin-top:0.2rem;word-break:break-all;">
                        {email}
                    </div>
                    <div style="margin-top:0.45rem;">
                        <span class="ss-badge-verified">Verified Account</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            for page_key, label in AUTHENTICATED_NAV.items():
                btn_type = "primary" if current_page == page_key else "secondary"
                if st.button(label, key=f"nav_{page_key}", use_container_width=True, type=btn_type):
                    st.session_state["active_page"] = page_key
                    st.rerun()

            st.divider()
            if st.button("Sign Out", key="nav_logout", use_container_width=True):
                with st.spinner("Ending session..."):
                    logout_user()
                st.session_state["active_page"] = "login"
                st.session_state["flash_success"] = "You have been signed out."
                st.rerun()
        else:
            for page_key, label in UNAUTHENTICATED_NAV.items():
                btn_type = "primary" if current_page == page_key else "secondary"
                if st.button(label, key=f"nav_{page_key}", use_container_width=True, type=btn_type):
                    st.session_state["active_page"] = page_key
                    st.rerun()

        st.divider()
        backend_up = check_health()
        status_color = "#10B981" if backend_up else "#EF4444"
        status_text = "API Online (Phase 1)" if backend_up else "API Unreachable"
        st.markdown(
            f"""
            <div style="font-size:0.78rem;color:#94A3B8;display:flex;align-items:center;gap:0.45rem;">
                <span style="width:8px;height:8px;border-radius:50%;background:{status_color};display:inline-block;"></span>
                <span>{status_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
