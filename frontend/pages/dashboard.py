"""Authenticated dashboard placeholder for Phase 1."""

from __future__ import annotations

import html
import streamlit as st

from frontend.styles import render_page_header


def render() -> None:
    user = st.session_state.get("current_user") or {}
    safe_email = html.escape(str(user.get("email", "Authenticated User")))

    render_page_header(
        "StockSense AI Workspace",
        f"Welcome, {safe_email}. Phase 1 authentication and security foundation is active.",
    )

    st.markdown(
        """
        <div class="ss-card">
            <span class="ss-badge-phase">Phase 1 Active — Foundation &amp; Auth</span>
            <div class="ss-card-title" style="margin-top:0.75rem;">
                Forecasting Dashboard Placeholder
            </div>
            <div class="ss-card-body">
                Market data ingestion, technical indicators, deep learning training, and price
                forecasting visualizations are intentionally deferred to subsequent development phases.
                No simulated market prices or placeholder predictions are displayed here.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="ss-card">
                <div class="ss-card-title">Upcoming Phase 2: Market Data &amp; Indicators</div>
                <div class="ss-card-body">
                    Historical stock price ingestion via Yahoo Finance (<code>yfinance</code>) /
                    Kaggle datasets, Moving Averages, RSI calculation, normalization, and
                    time-series sequence generation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="ss-card">
                <div class="ss-card-title">Upcoming Phase 3+: LSTM / GRU &amp; Evaluation</div>
                <div class="ss-card-body">
                    TensorFlow/Keras sequence modeling, RMSE evaluation, historical backtesting,
                    and actual-vs-predicted price visualization with Matplotlib.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
