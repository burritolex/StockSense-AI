"""Authenticated Indian stock LSTM forecasting dashboard (Phase 4.3)."""

from __future__ import annotations

import html

import streamlit as st

from frontend.api_client import (
    clear_auth_state,
    get_prediction_availability,
    request_stock_prediction,
)
from frontend.styles import render_page_header


def _render_availability_panel(avail: dict) -> None:
    status_code = str(avail.get("status", "unknown"))
    ready = bool(avail.get("prediction_available"))
    symbol_label = html.escape(str(avail.get("yahoo_symbol", "")))
    detail_text = html.escape(str(avail.get("detail", "")))

    if ready:
        st.success(f"{symbol_label} is ready for LSTM prediction.")
    elif status_code in {"data_stale", "insufficient_history", "model_not_trained", "stock_not_found"}:
        st.warning(f"{symbol_label} ({status_code}): {detail_text}")
    else:
        st.error(f"{symbol_label} ({status_code}): {detail_text}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Status", "Trained" if avail.get("model_available") else "Unavailable")
    c2.metric("Data Freshness", "Fresh" if avail.get("data_fresh") else "Stale / Missing")
    c3.metric("Model Version", str(avail.get("model_version") or "N/A"))
    lookback = avail.get("lookback_window")
    c4.metric("Lookback Window", f"{lookback}d" if lookback else "N/A")


def _render_prediction_panel(pred: dict) -> None:
    yahoo_sym = html.escape(str(pred.get("yahoo_symbol", "")))
    pred_close = float(pred["predicted_close_inr"])
    last_close = float(pred["last_available_close_inr"])
    change_inr = float(pred["predicted_change_inr"])
    change_pct = pred.get("predicted_change_percent")
    delta_label = (
        f"{change_inr:+.2f} INR ({change_pct:+.2f}%)"
        if change_pct is not None
        else f"{change_inr:+.2f} INR"
    )

    st.success(f"Prediction generated for {yahoo_sym}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Next Close (INR)", f"₹{pred_close:,.2f}", delta=delta_label)
    m2.metric("Last Close (INR)", f"₹{last_close:,.2f}")
    m3.metric("Last Trading Date", str(pred.get("last_available_date", "N/A")))
    m4.metric(
        "Model / Lookback",
        f"{pred.get('model_version', 'N/A')} ({pred.get('lookback_window', '?')}d)",
    )

    st.caption(
        f"Data freshness: {pred.get('data_freshness_status')} "
        f"({pred.get('data_age_days')}d old; max {pred.get('max_data_age_days')}d) | "
        f"Trained: {pred.get('model_trained_at_utc')} | "
        f"Generated: {pred.get('generated_at_utc')}"
    )
    st.info(str(pred.get("target_session_note", "")))
    st.warning(str(pred.get("disclaimer", "")))


def render() -> None:
    user = st.session_state.get("current_user") or {}
    safe_email = html.escape(str(user.get("email", "Authenticated User")))

    render_page_header(
        "StockSense AI Forecasting Dashboard",
        f"Welcome, {safe_email}. Query per-stock LSTM closing-price predictions for Indian equities (NSE/BSE).",
    )

    st.markdown(
        """
        <div class="ss-card">
            <span class="ss-badge-phase">Phase 4.3 Active — NSE/BSE LSTM Forecasting</span>
            <div class="ss-card-title" style="margin-top:0.75rem;">
                Per-Stock Next Trading Session Forecast
            </div>
            <div class="ss-card-body">
                Predictions use each stock's dedicated LSTM model artifacts and verified SQLite
                OHLCV + Phase 3 technical indicators (SMA, EMA, RSI, MACD). Models are never
                auto-trained or served with stale data.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("prediction_request_form"):
        col_ex, col_sym = st.columns([1, 2])
        with col_ex:
            exchange = st.selectbox("Exchange", options=["NSE", "BSE"], index=0)
        with col_sym:
            symbol = st.text_input(
                "Indian Stock Symbol",
                placeholder="e.g., RELIANCE, TCS, 500325",
            )

        btn_avail, btn_predict = st.columns(2)
        with btn_avail:
            check_clicked = st.form_submit_button("Check Model & Data Availability", use_container_width=True)
        with btn_predict:
            predict_clicked = st.form_submit_button("Generate Next-Close Prediction", type="primary", use_container_width=True)

    if check_clicked or predict_clicked:
        cleaned_symbol = symbol.strip()
        if not cleaned_symbol:
            st.warning("Enter an NSE or BSE stock symbol first.")
            return

        if check_clicked:
            res = get_prediction_availability(cleaned_symbol, exchange=exchange)
            if res.ok:
                st.session_state["last_prediction_availability"] = res.data
                st.session_state.pop("last_prediction_result", None)
            elif res.status_code == 401:
                st.session_state.pop("last_prediction_result", None)
                st.session_state.pop("last_prediction_availability", None)
                clear_auth_state()
                st.error("Your session has expired. Please sign in again.")
            else:
                st.error(res.error or "Failed to check model availability.")

        if predict_clicked:
            res = request_stock_prediction(cleaned_symbol, exchange=exchange)
            if res.ok:
                st.session_state["last_prediction_result"] = res.data
                st.session_state.pop("last_prediction_availability", None)
            elif res.status_code == 401:
                st.session_state.pop("last_prediction_result", None)
                st.session_state.pop("last_prediction_availability", None)
                clear_auth_state()
                st.error("Your session has expired. Please sign in again.")
            else:
                st.session_state.pop("last_prediction_result", None)
                st.error(res.error or "Prediction could not be generated.")

    if "last_prediction_result" in st.session_state:
        _render_prediction_panel(st.session_state["last_prediction_result"])
    elif "last_prediction_availability" in st.session_state:
        _render_availability_panel(st.session_state["last_prediction_availability"])

    st.warning(
        "Experimental Forecast Disclaimer: StockSense AI LSTM outputs are experimental machine-learning "
        "estimates for informational and academic research only. They do not guarantee future prices "
        "or constitute financial/investment advice."
    )
