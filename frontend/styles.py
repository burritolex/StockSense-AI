"""Shared fintech styling and UI helpers for StockSense AI."""

from __future__ import annotations

import html
import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background-color: #0B1220;
    color: #F8FAFC;
}

section[data-testid="stSidebar"] {
    background-color: #0E1729;
    border-right: 1px solid #1E293B;
}

.ss-brand-header {
    padding: 0.5rem 0 1.25rem 0;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 1.25rem;
}

.ss-brand-title {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
}

.ss-brand-accent {
    color: #10B981;
}

.ss-brand-sub {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-top: 0.25rem;
}

.ss-card {
    background-color: #111B2E;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.ss-card-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #F8FAFC;
    margin-bottom: 0.45rem;
}

.ss-card-body {
    font-size: 0.9rem;
    line-height: 1.55;
    color: #CBD5E1;
}

.ss-badge-verified {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 9999px;
    background-color: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #34D399;
    font-size: 0.75rem;
    font-weight: 600;
}

.ss-badge-phase {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 9999px;
    background-color: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.4);
    color: #60A5FA;
    font-size: 0.75rem;
    font-weight: 600;
}

.ss-page-header {
    margin-bottom: 1.5rem;
}

.ss-page-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0 0 0.35rem 0;
}

.ss-page-subtitle {
    font-size: 0.95rem;
    color: #94A3B8;
    margin: 0;
}

div[data-testid="stForm"] {
    background-color: #111B2E;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 1.5rem;
}

div.stButton > button[kind="primary"] {
    background-color: #3B82F6;
    border-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
    border-radius: 8px;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #2563EB;
    border-color: #2563EB;
}

div.stButton > button[kind="secondary"] {
    border-color: #1E293B;
    background-color: #131F35;
    color: #E2E8F0;
    border-radius: 8px;
}
</style>
"""


def inject_styles() -> None:
    """Apply StockSense AI dark-navy fintech CSS."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent header across all application pages."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="ss-page-header">
            <h1 class="ss-page-title">{safe_title}</h1>
            <p class="ss-page-subtitle">{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
