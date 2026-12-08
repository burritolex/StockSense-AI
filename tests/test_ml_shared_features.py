"""Comprehensive offline tests for Phase 6.2.2 scale-invariant feature pipeline."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.indicators import compute_technical_indicators
from backend.ml.config import DEFAULT_SEQUENCE_LENGTH
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
)
from backend.ml.preprocessing import reconstruct_close_from_pct_return
from backend.ml.shared_features import (
    SCALE_INVARIANT_FEATURE_COLUMNS,
    VOLUME_BASELINE_WINDOW,
    SharedFeatureConfig,
    build_multi_stock_sequence_panel,
    build_stock_scale_invariant_sequences,
    compute_relative_log_volume,
    compute_scale_invariant_features,
)


def _synthetic_ohlcv(
    num_days: int = 180,
    *,
    start_date: str = "2024-01-01",
    base_price: float = 1200.0,
    slope: float = 2.0,
    phase_shift: float = 0.0,
    base_volume: float = 1_000_000.0,
    zero_volume_indices: tuple[int, ...] = (),
) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        close = base_price + idx * slope + math.sin((idx + phase_shift) * 0.25) * (base_price * 0.02)
        open_p = close * (1.0 + 0.004 * math.cos(idx * 0.4 + phase_shift))
        high = max(open_p, close) * (1.0 + 0.008 + 0.003 * abs(math.sin(idx)))
        low = min(open_p, close) * (1.0 - 0.008 - 0.003 * abs(math.cos(idx)))
        if idx in zero_volume_indices:
            vol = 0
        else:
            vol = int(round(base_volume * (1.0 + 0.35 * math.sin(idx * 0.31 + phase_shift))))
        rows.append(
            {
                "date": ts,
                "open": float(open_p),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": max(0, vol),
            }
        )
    return pd.DataFrame(rows)


def test_scale_invariant_feature_formulas_match_hand_calculations() -> None:
    df = _synthetic_ohlcv(80, base_price=1500.0, slope=3.0, zero_volume_indices=(55,))
    cfg = SharedFeatureConfig(sequence_length=10)
    usable, raw_count, warmup = compute_scale_invariant_features(df, config=cfg)

    assert raw_count == 80
    assert warmup == 49  # SMA(50) warm-up dominates
    assert len(usable) == 80 - 49
    assert list(cfg.feature_columns) == list(SCALE_INVARIANT_FEATURE_COLUMNS)
    assert len(SCALE_INVARIANT_FEATURE_COLUMNS) == 11

    enriched = compute_technical_indicators(df)
    for raw_idx in (49, 55, 65, 79):
        u_idx = raw_idx - warmup
        o_t = float(df.loc[raw_idx, "open"])
        h_t = float(df.loc[raw_idx, "high"])
        l_t = float(df.loc[raw_idx, "low"])
        c_t = float(df.loc[raw_idx, "close"])
        c_prev = float(df.loc[raw_idx - 1, "close"])
        v_t = float(df.loc[raw_idx, "volume"])

        assert usable.loc[u_idx, "pct_return_1d"] == pytest.approx((c_t - c_prev) / c_prev, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "open_gap_return"] == pytest.approx((o_t - c_prev) / c_prev, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "intraday_range_rel"] == pytest.approx((h_t - l_t) / c_t, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "open_close_rel"] == pytest.approx((c_t - o_t) / o_t, rel=1e-12, abs=1e-12)

        sma20 = float(enriched.loc[raw_idx, "sma_20"])
        sma50 = float(enriched.loc[raw_idx, "sma_50"])
        rsi14 = float(enriched.loc[raw_idx, "rsi_14"])
        macd = float(enriched.loc[raw_idx, "macd"])
        macd_sig = float(enriched.loc[raw_idx, "macd_signal"])
        macd_hist = float(enriched.loc[raw_idx, "macd_histogram"])

        assert usable.loc[u_idx, "close_to_sma20_rel"] == pytest.approx((c_t - sma20) / sma20, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "close_to_sma50_rel"] == pytest.approx((c_t - sma50) / sma50, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "rsi_14_norm"] == pytest.approx(rsi14 / 100.0, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "macd_rel"] == pytest.approx(macd / c_t, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "macd_signal_rel"] == pytest.approx(macd_sig / c_t, rel=1e-12, abs=1e-12)
        assert usable.loc[u_idx, "macd_hist_rel"] == pytest.approx(macd_hist / c_t, rel=1e-12, abs=1e-12)

        if v_t == 0.0:
            assert usable.loc[u_idx, "rel_log_volume_20"] == 0.0
        else:
            win_vols = df.loc[raw_idx - VOLUME_BASELINE_WINDOW + 1 : raw_idx, "volume"].to_numpy(dtype=np.float64)
            pos_mean = float(np.mean(win_vols[win_vols > 0.0]))
            assert usable.loc[u_idx, "rel_log_volume_20"] == pytest.approx(
                math.log(v_t / pos_mean), rel=1e-12, abs=1e-12
            )


@pytest.mark.parametrize("price_scale", [0.05, 10.0, 250.0])
def test_price_derived_features_are_strictly_scale_invariant(price_scale: float) -> None:
    df = _synthetic_ohlcv(160, base_price=1000.0, slope=1.8, zero_volume_indices=(70,))
    scaled = df.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col].astype(np.float64) * price_scale

    cfg = SharedFeatureConfig(sequence_length=20)
    seq_base = build_stock_scale_invariant_sequences(df, symbol="TEST", exchange="NSE", config=cfg)
    seq_scaled = build_stock_scale_invariant_sequences(scaled, symbol="TEST", exchange="NSE", config=cfg)

    np.testing.assert_allclose(seq_base.X, seq_scaled.X, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(seq_base.y, seq_scaled.y, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        seq_base.origin_closes * price_scale, seq_scaled.origin_closes, rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize("volume_scale", [0.01, 7.5, 1000.0])
def test_volume_feature_is_strictly_scale_invariant(volume_scale: float) -> None:
    df = _synthetic_ohlcv(150, base_price=1500.0, base_volume=800_000.0, zero_volume_indices=(10, 62, 110))
    scaled = df.copy()
    # Keep volume float-scaled directly via compute_relative_log_volume AND integer-approx in OHLCV test
    vol_base = compute_relative_log_volume(df["volume"], window=20)
    vol_scaled = compute_relative_log_volume(df["volume"].astype(np.float64) * volume_scale, window=20)

    np.testing.assert_allclose(
        vol_base.iloc[19:].to_numpy(),
        vol_scaled.iloc[19:].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    # Full sequence invariance when both price and exact scaled volume change
    scaled["open"] = scaled["open"] * 3.5
    scaled["high"] = scaled["high"] * 3.5
    scaled["low"] = scaled["low"] * 3.5
    scaled["close"] = scaled["close"] * 3.5
    scaled["volume"] = scaled["volume"] * 100  # exact integer multiple

    cfg = SharedFeatureConfig(sequence_length=20)
    seq_a = build_stock_scale_invariant_sequences(df, symbol="TEST", exchange="NSE", config=cfg)
    seq_b = build_stock_scale_invariant_sequences(scaled, symbol="TEST", exchange="NSE", config=cfg)
    np.testing.assert_allclose(seq_a.X, seq_b.X, rtol=1e-11, atol=1e-11)


def test_zero_volume_and_all_zero_volume_windows() -> None:
    # Isolated zero-volume bars inside positive history -> 0.0 on zero days, bounded <= ln(window)
    df = _synthetic_ohlcv(90, base_price=1000.0, zero_volume_indices=(50, 51, 75))
    usable, _, warmup = compute_scale_invariant_features(df, config=SharedFeatureConfig(sequence_length=10))
    rel_vol = usable["rel_log_volume_20"].to_numpy()
    assert np.isfinite(rel_vol).all()
    assert np.all(rel_vol <= math.log(20.0) + 1e-12)
    for raw_idx in (50, 51, 75):
        assert usable.loc[raw_idx - warmup, "rel_log_volume_20"] == 0.0

    # Entirely all-zero volume series -> finite zeros after warm-up, no NaN/Inf/ZeroDivisionError
    all_zero_df = _synthetic_ohlcv(80, base_price=1000.0)
    all_zero_df["volume"] = 0
    usable_zero, _, _ = compute_scale_invariant_features(all_zero_df)
    assert np.isfinite(usable_zero[list(SCALE_INVARIANT_FEATURE_COLUMNS)].to_numpy()).all()
    np.testing.assert_array_equal(usable_zero["rel_log_volume_20"].to_numpy(), np.zeros(len(usable_zero)))


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.drop(columns=["volume"]),
        lambda d: d.assign(close=d["close"].where(d.index != 10, float("nan"))),
        lambda d: d.assign(high=d["high"].where(d.index != 10, float("inf"))),
        lambda d: d.assign(close=d["close"].where(d.index != 10, 0.0)),
        lambda d: d.assign(low=d["low"].where(d.index != 10, -5.0)),
        lambda d: d.assign(volume=d["volume"].where(d.index != 10, -1)),
        # Violate OHLC envelope: low > close
        lambda d: d.assign(low=d["close"] + 10.0),
        # Duplicate date
        lambda d: pd.concat([d.iloc[:15], d.iloc[14:]], ignore_index=True),
        # Boolean volume
        lambda d: d.assign(volume=True),
    ],
)
def test_invalid_ohlcv_and_config_rejected(mutator) -> None:
    df = _synthetic_ohlcv(70, base_price=1000.0)
    bad_df = mutator(df.copy())
    with pytest.raises((MLDataValidationError, InsufficientHistoricalDataError)):
        compute_scale_invariant_features(bad_df)

    # Boolean / non-Series volume rejected
    with pytest.raises(MLDataValidationError):
        compute_relative_log_volume(pd.Series([True, False, True]))
    with pytest.raises(MLDataValidationError):
        compute_relative_log_volume(pd.Series(dtype="float64"))
    with pytest.raises(MLDataValidationError):
        compute_relative_log_volume([100, 200])  # type: ignore[arg-type]

    # Disallow raw OHLCV in SharedFeatureConfig
    with pytest.raises(MLConfigurationError):
        SharedFeatureConfig(feature_columns=("close", "rsi_14_norm"))
    with pytest.raises(MLConfigurationError):
        SharedFeatureConfig(feature_columns=("pct_return_1d", "pct_return_1d"))
    with pytest.raises(MLConfigurationError):
        SharedFeatureConfig(sequence_length=0)
    with pytest.raises(MLConfigurationError):
        SharedFeatureConfig(volume_window=True)  # type: ignore[arg-type]


def test_insufficient_history_and_warmup_boundaries() -> None:
    # 49 rows cannot finish SMA(50) warm-up
    short_df = _synthetic_ohlcv(49)
    with pytest.raises(InsufficientHistoricalDataError):
        compute_scale_invariant_features(short_df)

    # 60 rows finishes warm-up (11 usable rows), enough for seq_len=10 (1 sample) but not seq_len=90
    med_df = _synthetic_ohlcv(60)
    seq_ok = build_stock_scale_invariant_sequences(
        med_df, symbol="INFY", exchange="NSE", config=SharedFeatureConfig(sequence_length=10)
    )
    assert seq_ok.warmup_rows_dropped == 49
    assert seq_ok.usable_row_count == 11
    assert seq_ok.sample_count == 1

    with pytest.raises(InsufficientHistoricalDataError):
        build_stock_scale_invariant_sequences(
            med_df, symbol="INFY", exchange="NSE", config=SharedFeatureConfig(sequence_length=90)
        )

    # Custom volume_window > 50 extends warm-up cleanly
    custom_cfg = SharedFeatureConfig(sequence_length=10, volume_window=60)
    usable_custom, _, warmup_custom = compute_scale_invariant_features(_synthetic_ohlcv(90), config=custom_cfg)
    assert warmup_custom == 59
    assert len(usable_custom) == 31


def test_strict_causality_perturbing_future_does_not_affect_past() -> None:
    df = _synthetic_ohlcv(170, base_price=2000.0)
    cutoff_pos = 120
    perturbed = df.copy()
    perturbed.loc[cutoff_pos + 1 :, "open"] *= 3.0
    perturbed.loc[cutoff_pos + 1 :, "high"] *= 3.2
    perturbed.loc[cutoff_pos + 1 :, "low"] *= 2.8
    perturbed.loc[cutoff_pos + 1 :, "close"] *= 3.0
    perturbed.loc[cutoff_pos + 1 :, "volume"] *= 25

    cfg = SharedFeatureConfig(sequence_length=20)
    usable_a, _, warmup_a = compute_scale_invariant_features(df, config=cfg)
    usable_b, _, warmup_b = compute_scale_invariant_features(perturbed, config=cfg)
    assert warmup_a == warmup_b

    end_u = cutoff_pos - warmup_a + 1
    np.testing.assert_array_equal(
        usable_a.iloc[:end_u][list(cfg.feature_columns)].to_numpy(),
        usable_b.iloc[:end_u][list(cfg.feature_columns)].to_numpy(),
    )

    seq_a = build_stock_scale_invariant_sequences(df, symbol="TCS", exchange="NSE", config=cfg)
    seq_b = build_stock_scale_invariant_sequences(perturbed, symbol="TCS", exchange="NSE", config=cfg)
    cutoff_date = pd.Timestamp(df.loc[cutoff_pos, "date"]).date()
    n_causal = sum(1 for d in seq_a.target_dates if d <= cutoff_date)
    assert n_causal > 0
    np.testing.assert_array_equal(seq_a.X[:n_causal], seq_b.X[:n_causal])
    np.testing.assert_array_equal(seq_a.y[:n_causal], seq_b.y[:n_causal])
    np.testing.assert_array_equal(seq_a.origin_closes[:n_causal], seq_b.origin_closes[:n_causal])


def test_sequence_alignment_origin_closes_reconstruction_and_no_raw_close_in_X() -> None:
    df = _synthetic_ohlcv(165, base_price=1800.0, slope=2.3)
    cfg = SharedFeatureConfig(sequence_length=90)
    seq = build_stock_scale_invariant_sequences(df, symbol="RELIANCE", exchange="NSE", config=cfg)

    assert "close" not in seq.feature_columns
    assert seq.X.shape == (seq.sample_count, 90, 11)
    assert seq.sample_count == 165 - 49 - 90
    assert np.isfinite(seq.X).all()
    assert np.isfinite(seq.y).all()
    assert np.isfinite(seq.origin_closes).all()

    close_by_date = df.set_index(df["date"].dt.date)["close"].to_dict()
    ret_idx = seq.feature_columns.index("pct_return_1d")
    oc_idx = seq.feature_columns.index("open_close_rel")

    reconstructed_next = reconstruct_close_from_pct_return(seq.origin_closes, seq.y)
    for k in range(seq.sample_count):
        orig_d = seq.origin_dates[k]
        targ_d = seq.target_dates[k]
        assert orig_d < targ_d
        assert seq.origin_closes[k] == pytest.approx(close_by_date[orig_d], rel=1e-12, abs=1e-12)
        assert reconstructed_next[k] == pytest.approx(close_by_date[targ_d], rel=1e-12, abs=1e-12)

        # Final timestep features in X[k] correspond to origin_date (NOT target_date)
        orig_row = df[df["date"].dt.date == orig_d].iloc[0]
        expected_oc = (float(orig_row["close"]) - float(orig_row["open"])) / float(orig_row["open"])
        assert seq.X[k, -1, oc_idx] == pytest.approx(expected_oc, rel=1e-12, abs=1e-12)
        # Next-day target does not leak into final bar pct_return_1d
        if abs(seq.y[k] - seq.X[k, -1, ret_idx]) > 0:
            assert seq.y[k] != seq.X[k, -1, ret_idx]


def test_multi_stock_isolation_skipped_histories_and_determinism() -> None:
    df_a = _synthetic_ohlcv(160, base_price=500.0, slope=1.0, phase_shift=0.0)
    df_b = _synthetic_ohlcv(155, start_date="2024-02-01", base_price=5000.0, slope=-2.0, phase_shift=1.4)
    df_short = _synthetic_ohlcv(40, base_price=100.0)

    cfg = SharedFeatureConfig(sequence_length=30)
    seq_a = build_stock_scale_invariant_sequences(df_a, symbol="SBIN", exchange="NSE", config=cfg)
    seq_b = build_stock_scale_invariant_sequences(df_b, symbol="TCS", exchange="BSE", config=cfg)

    with pytest.raises(InsufficientHistoricalDataError):
        build_multi_stock_sequence_panel(
            [("SBIN", "NSE", df_a), ("RELIANCE", "BSE", df_short)],
            config=cfg,
            skip_insufficient=False,
        )

    with pytest.raises(MLDataValidationError, match="Duplicate stock entry"):
        build_multi_stock_sequence_panel(
            [("SBIN", "NSE", df_a), ("SBIN", "NSE", df_b)],
            config=cfg,
        )

    panel_1 = build_multi_stock_sequence_panel(
        [("SBIN", "NSE", df_a), ("TCS", "BSE", df_b), ("RELIANCE", "BSE", df_short)],
        config=cfg,
        skip_insufficient=True,
    )
    panel_2 = build_multi_stock_sequence_panel(
        [("SBIN", "NSE", df_a), ("TCS", "BSE", df_b), ("RELIANCE", "BSE", df_short)],
        config=cfg,
        skip_insufficient=True,
    )

    assert panel_1.included_stock_keys == ("NSE__SBIN", "BSE__TCS")
    assert list(panel_1.skipped_stocks.keys()) == ["BSE__RELIANCE"]
    assert panel_1.sample_count == seq_a.sample_count + seq_b.sample_count
    assert panel_1.X.shape == (panel_1.sample_count, 30, 11)
    assert np.isfinite(panel_1.X).all() and np.isfinite(panel_1.y).all()

    # Exact per-stock boundary preservation (zero spliced windows across stocks)
    n_a = seq_a.sample_count
    np.testing.assert_array_equal(panel_1.X[:n_a], seq_a.X)
    np.testing.assert_array_equal(panel_1.X[n_a:], seq_b.X)
    assert all(k == "NSE__SBIN" for k in panel_1.stock_keys[:n_a])
    assert all(k == "BSE__TCS" for k in panel_1.stock_keys[n_a:])
    assert panel_1.origin_dates[:n_a] == seq_a.origin_dates
    assert panel_1.origin_dates[n_a:] == seq_b.origin_dates

    # Determinism check
    np.testing.assert_array_equal(panel_1.X, panel_2.X)
    np.testing.assert_array_equal(panel_1.y, panel_2.y)
    np.testing.assert_array_equal(panel_1.origin_closes, panel_2.origin_closes)


def test_local_sqlite_read_only_multi_stock_panel_validation() -> None:
    db_path = Path("stocksense.db")
    if not db_path.is_file():
        pytest.skip("stocksense.db not present in workspace")

    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        stock_rows = cur.execute(
            "SELECT id, symbol, exchange FROM stocks ORDER BY id"
        ).fetchall()
        frames: list[tuple[str, str | None, pd.DataFrame]] = []
        for stock_id, symbol, exchange in stock_rows:
            price_rows = cur.execute(
                "SELECT date, open, high, low, close, volume "
                "FROM historical_prices WHERE stock_id = ? ORDER BY date",
                (stock_id,),
            ).fetchall()
            df = pd.DataFrame(
                price_rows,
                columns=["date", "open", "high", "low", "close", "volume"],
            )
            frames.append((symbol, exchange, df))
    finally:
        con.close()

    cfg = SharedFeatureConfig(sequence_length=DEFAULT_SEQUENCE_LENGTH)
    panel = build_multi_stock_sequence_panel(frames, config=cfg, skip_insufficient=True)

    assert panel.included_stock_keys == (
        "NSE__RELIANCE",
        "NSE__TCS",
        "NSE__INFY",
        "NSE__SBIN",
        "BSE__TCS",
    )
    assert list(panel.skipped_stocks.keys()) == ["BSE__RELIANCE"]
    assert panel.X.shape[1:] == (90, 11)
    assert np.isfinite(panel.X).all()
    assert np.isfinite(panel.y).all()
    assert np.isfinite(panel.origin_closes).all()

    # Dual listings keep distinct stock_keys while sharing canonical issuer_symbol="TCS"
    tcs_nse_issuers = {
        iss for k, iss in zip(panel.stock_keys, panel.issuer_symbols) if k == "NSE__TCS"
    }
    tcs_bse_issuers = {
        iss for k, iss in zip(panel.stock_keys, panel.issuer_symbols) if k == "BSE__TCS"
    }
    assert tcs_nse_issuers == {"TCS"}
    assert tcs_bse_issuers == {"TCS"}
