"""Comprehensive offline tests for Phase 6.3.1 issuer-aware shared dataset preparation."""

from __future__ import annotations

import copy
import math
import sqlite3
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.ml.config import DEFAULT_SEQUENCE_LENGTH
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
    ScalerUsageError,
)
from backend.ml.shared_dataset import (
    SharedDatasetConfig,
    SharedFeatureScaler,
    compute_sample_weights,
    prepare_shared_dataset,
    resolve_issuer_keys,
)
from backend.ml.shared_features import (
    SCALE_INVARIANT_FEATURE_COLUMNS,
    MultiStockSequencePanel,
    SharedFeatureConfig,
    build_multi_stock_sequence_panel,
)


def _synthetic_ohlcv(
    num_days: int = 160,
    *,
    start_date: str = "2024-01-01",
    base_price: float = 1200.0,
    slope: float = 1.5,
    phase_shift: float = 0.0,
    base_volume: float = 1_000_000.0,
    drop_dates: tuple[int, ...] = (),
) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        if idx in drop_dates:
            continue
        close = base_price + idx * slope + math.sin((idx + phase_shift) * 0.25) * (base_price * 0.025)
        open_p = close * (1.0 + 0.004 * math.cos(idx * 0.4 + phase_shift))
        high = max(open_p, close) * (1.0 + 0.009)
        low = min(open_p, close) * (1.0 - 0.009)
        vol = int(round(base_volume * (1.0 + 0.3 * math.sin(idx * 0.3 + phase_shift))))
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


def _build_synthetic_panel(
    *,
    seq_len: int = 15,
    num_days: int = 150,
    include_tcs_dual_listing: bool = True,
    missing_bse_indices: tuple[int, ...] = (72, 118),
) -> MultiStockSequencePanel:
    frames: list[tuple[str, str | None, pd.DataFrame]] = [
        ("RELIANCE", "NSE", _synthetic_ohlcv(num_days, base_price=1400.0, slope=1.2, phase_shift=0.0)),
        ("TCS", "NSE", _synthetic_ohlcv(num_days, base_price=3200.0, slope=-0.8, phase_shift=0.7)),
        ("INFY", "NSE", _synthetic_ohlcv(num_days, base_price=1600.0, slope=1.8, phase_shift=1.4)),
        ("SBIN", "NSE", _synthetic_ohlcv(num_days, base_price=800.0, slope=0.9, phase_shift=2.1)),
    ]
    if include_tcs_dual_listing:
        frames.append(
            (
                "TCS",
                "BSE",
                _synthetic_ohlcv(
                    num_days,
                    base_price=3198.0,
                    slope=-0.8,
                    phase_shift=0.7,
                    base_volume=250_000.0,
                    drop_dates=missing_bse_indices,
                ),
            )
        )
    return build_multi_stock_sequence_panel(
        frames,
        config=SharedFeatureConfig(sequence_length=seq_len),
        skip_insufficient=False,
    )


def test_metadata_preservation_chronological_splits_and_no_cross_stock_sequences() -> None:
    panel = _build_synthetic_panel(seq_len=15, num_days=140, include_tcs_dual_listing=True)
    cfg = SharedDatasetConfig(
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        scaler_method="robust",
        weighting_strategy="equal_issuer",
    )
    ds = prepare_shared_dataset(panel, config=cfg)

    assert ds.metadata.boundary_basis == "target_date"
    assert ds.metadata.feature_columns == SCALE_INVARIANT_FEATURE_COLUMNS
    assert ds.metadata.sequence_length == 15
    assert ds.metadata.configured_split_ratios == {"train": 0.70, "validation": 0.15, "test": 0.15}
    assert sum(ds.metadata.realized_known_sample_ratios.values()) == pytest.approx(1.0)
    assert ds.metadata.train_target_end_date < ds.metadata.validation_target_start_date
    assert ds.metadata.validation_target_end_date < ds.metadata.test_target_start_date
    assert ds.metadata.scaler_fit_sample_count == ds.train.sample_count
    assert ds.metadata.scaler_fit_max_target_date == max(ds.train.target_dates)

    # Every sample retains aligned provenance across splits and sums cleanly back to panel total
    total_out = (
        ds.train.sample_count + ds.validation.sample_count + ds.test_known_issuers.sample_count
    )
    assert total_out == panel.sample_count
    assert ds.unseen_tuning_validation is None
    assert ds.unseen_final_test is None

    for split in (ds.train, ds.validation, ds.test_known_issuers):
        n = split.sample_count
        assert split.X.shape == (n, 15, 11)
        assert split.y.shape == (n,)
        assert split.origin_closes.shape == (n,)
        assert len(split.origin_dates) == n
        assert len(split.target_dates) == n
        assert len(split.stock_keys) == n
        assert len(split.issuer_keys) == n
        assert len(split.exchanges) == n
        assert np.isfinite(split.X).all() and np.isfinite(split.y).all()
        assert all(o < t for o, t in zip(split.origin_dates, split.target_dates))

    # No training labels at/after validation boundary; no validation labels at/after test boundary
    assert max(ds.train.target_dates) < ds.metadata.validation_target_start_date
    assert max(ds.validation.target_dates) < ds.metadata.test_target_start_date

    # Zero sequence crossing stock boundaries: provenance and origin_closes preserved from original panel
    reconstructed = np.concatenate(
        [ds.train.origin_closes, ds.validation.origin_closes, ds.test_known_issuers.origin_closes]
    )
    assert sorted(reconstructed.tolist()) == pytest.approx(sorted(panel.origin_closes.tolist()))


def test_tcs_dual_listings_grouped_and_excluded_together_when_held_out() -> None:
    panel = _build_synthetic_panel(seq_len=15, num_days=145, include_tcs_dual_listing=True)
    cfg = SharedDatasetConfig(
        tuning_unseen_issuers=("infy",),
        final_unseen_issuers=("tcs",),
    )
    ds = prepare_shared_dataset(panel, config=cfg)

    assert ds.metadata.issuer_to_stocks["TCS"] == ("BSE__TCS", "NSE__TCS")
    assert ds.metadata.train_issuers == ("RELIANCE", "SBIN")
    assert ds.metadata.tuning_unseen_issuers == ("INFY",)
    assert ds.metadata.final_unseen_issuers == ("TCS",)

    # Neither NSE__TCS nor BSE__TCS may appear in train/val/known-test or scaler fit
    for split in (ds.train, ds.validation, ds.test_known_issuers):
        assert "TCS" not in split.issuer_keys
        assert "NSE__TCS" not in split.stock_keys
        assert "BSE__TCS" not in split.stock_keys
        assert "INFY" not in split.issuer_keys

    # Both TCS listings appear together in unseen_final_test strictly on/after test_start_date
    assert ds.unseen_final_test is not None
    assert set(ds.unseen_final_test.issuer_keys) == {"TCS"}
    assert set(ds.unseen_final_test.stock_keys) == {"NSE__TCS", "BSE__TCS"}
    assert min(ds.unseen_final_test.target_dates) >= ds.metadata.test_target_start_date

    # Tuning unseen issuer lives exclusively in validation window
    assert ds.unseen_tuning_validation is not None
    assert set(ds.unseen_tuning_validation.issuer_keys) == {"INFY"}
    assert min(ds.unseen_tuning_validation.target_dates) >= ds.metadata.validation_target_start_date
    assert max(ds.unseen_tuning_validation.target_dates) <= ds.metadata.validation_target_end_date


def test_unknown_issuer_handling_and_config_validation() -> None:
    panel = _build_synthetic_panel(seq_len=15, num_days=140, include_tcs_dual_listing=False)
    # Blank out issuer identifiers for two different stock entries
    stock_a = panel.stock_keys[0]
    stock_b = panel.stock_keys[-1]
    masked_issuers = tuple(
        "" if k in {stock_a, stock_b} else iss
        for k, iss in zip(panel.stock_keys, panel.issuer_symbols)
    )
    panel_with_unknown = replace(panel, issuer_symbols=masked_issuers)

    # Strict mode rejects missing issuer IDs without inventing mappings
    with pytest.raises(MLDataValidationError, match="Missing issuer identifier"):
        resolve_issuer_keys(panel_with_unknown, allow_unknown_issuers=False)

    # Opt-in safe mode isolates each unknown listing under its own key without merging them
    resolved, issuer_to_stocks, unknown_keys = resolve_issuer_keys(
        panel_with_unknown, allow_unknown_issuers=True
    )
    assert unknown_keys == tuple(sorted([stock_a, stock_b]))
    assert issuer_to_stocks[f"UNKNOWN_ISSUER__{stock_a}"] == (stock_a,)
    assert issuer_to_stocks[f"UNKNOWN_ISSUER__{stock_b}"] == (stock_b,)
    assert len(set(resolved)) == len(set(panel.issuer_symbols))

    ds_unknown = prepare_shared_dataset(
        panel_with_unknown, config=SharedDatasetConfig(allow_unknown_issuers=True)
    )
    assert ds_unknown.metadata.unknown_issuer_stock_keys == unknown_keys

    # Overlapping tuning & final unseen issuers rejected
    with pytest.raises(MLConfigurationError, match="disjoint"):
        SharedDatasetConfig(tuning_unseen_issuers=("TCS",), final_unseen_issuers=("tcs",))
    with pytest.raises(MLConfigurationError):
        SharedDatasetConfig(scaler_method="minmax")
    with pytest.raises(MLConfigurationError):
        SharedDatasetConfig(weighting_strategy="random")
    with pytest.raises(MLConfigurationError):
        SharedDatasetConfig(train_ratio=0.5, validation_ratio=0.2, test_ratio=0.2)


def test_missing_trading_dates_and_unseen_historical_context_without_leakage() -> None:
    # SBIN starts later and misses multiple trading days; TCS.NS is held out as unseen issuer
    frames: list[tuple[str, str | None, pd.DataFrame]] = [
        ("RELIANCE", "NSE", _synthetic_ohlcv(150, base_price=1400.0, drop_dates=(65, 95))),
        ("INFY", "NSE", _synthetic_ohlcv(150, base_price=1600.0)),
        ("SBIN", "NSE", _synthetic_ohlcv(150, base_price=800.0, drop_dates=(0, 1, 2, 80, 110, 130))),
        ("TCS", "NSE", _synthetic_ohlcv(150, base_price=3500.0, slope=2.5)),
    ]
    panel = build_multi_stock_sequence_panel(frames, config=SharedFeatureConfig(sequence_length=20))
    ds = prepare_shared_dataset(panel, config=SharedDatasetConfig(final_unseen_issuers=("TCS",)))

    # Unseen issuer test samples occur strictly on/after test_start_date, while their origin_dates
    # legitimately draw causal historical context prior to test_start_date
    assert ds.unseen_final_test is not None
    assert min(ds.unseen_final_test.target_dates) >= ds.metadata.test_target_start_date
    assert min(ds.unseen_final_test.origin_dates) < ds.metadata.test_target_start_date

    # Perturbing unseen issuer and validation/test data must NOT alter fitted scaler parameters
    mutated_X = panel.X.copy()
    cutoff = ds.metadata.train_target_end_date
    for i in range(panel.sample_count):
        if panel.issuer_symbols[i] == "TCS" or panel.target_dates[i] > cutoff:
            mutated_X[i] = mutated_X[i] * 50.0 + 999.0
    mutated_panel = replace(panel, X=mutated_X)

    for method in ("robust", "standard"):
        ds_orig = prepare_shared_dataset(
            panel, config=SharedDatasetConfig(scaler_method=method, final_unseen_issuers=("TCS",))
        )
        ds_mut = prepare_shared_dataset(
            mutated_panel,
            config=SharedDatasetConfig(scaler_method=method, final_unseen_issuers=("TCS",)),
        )
        np.testing.assert_array_equal(ds_orig.feature_scaler.center_, ds_mut.feature_scaler.center_)
        np.testing.assert_array_equal(ds_orig.feature_scaler.scale_, ds_mut.feature_scaler.scale_)
        assert ds_orig.feature_scaler.n_sequences_seen_ == ds_orig.train.sample_count


def test_shared_feature_scaler_contracts_immutability_serialization_and_column_order() -> None:
    cols = SCALE_INVARIANT_FEATURE_COLUMNS
    scaler = SharedFeatureScaler(feature_names=cols, method="robust")

    with pytest.raises(ScalerUsageError, match="fitted"):
        scaler.transform(np.zeros((2, 5, len(cols))))

    train_X = np.random.default_rng(42).normal(size=(12, 10, len(cols)))
    scaler.fit(train_X, feature_names=cols)
    center_snap = scaler.center_.copy()
    scale_snap = scaler.scale_.copy()

    # Refitting rejected
    with pytest.raises(ScalerUsageError, match="already fitted"):
        scaler.fit(train_X, feature_names=cols)

    # Feature-column order mismatch rejected
    swapped_cols = (cols[1], cols[0], *cols[2:])
    with pytest.raises(ScalerUsageError, match="ordering mismatch"):
        scaler.transform(np.ones((2, 10, len(cols))), feature_names=swapped_cols)

    # Transforming new data does not mutate fitted parameters
    _ = scaler.transform(np.ones((4, 10, len(cols))) * 25.0, feature_names=cols)
    np.testing.assert_array_equal(scaler.center_, center_snap)
    np.testing.assert_array_equal(scaler.scale_, scale_snap)

    # JSON round-trip preserves exact parameters
    restored = SharedFeatureScaler.from_dict(scaler.to_dict())
    np.testing.assert_allclose(restored.center_, scaler.center_)
    np.testing.assert_allclose(restored.scale_, scaler.scale_)
    assert restored.feature_names == scaler.feature_names
    assert restored.method == scaler.method

    # Constant feature column safely sets scale=1.0 instead of dividing by zero
    const_scaler = SharedFeatureScaler(feature_names=("f1", "f2"), method="standard")
    const_X = np.array([[5.0, 1.0], [5.0, 3.0], [5.0, 5.0]], dtype=np.float64)
    const_scaler.fit(const_X, feature_names=("f1", "f2"))
    assert const_scaler.scale_[0] == 1.0
    out_const = const_scaler.transform(const_X)
    assert np.isfinite(out_const).all()
    assert np.all(out_const[:, 0] == 0.0)


def test_balanced_weighting_determinism_and_zero_duplication() -> None:
    panel = _build_synthetic_panel(seq_len=15, num_days=140, include_tcs_dual_listing=True)

    ds_eq_1 = prepare_shared_dataset(
        panel, config=SharedDatasetConfig(weighting_strategy="equal_issuer")
    )
    ds_eq_2 = prepare_shared_dataset(
        panel, config=SharedDatasetConfig(weighting_strategy="equal_issuer")
    )
    # Deterministic splits and weights
    np.testing.assert_array_equal(ds_eq_1.train.X, ds_eq_2.train.X)
    np.testing.assert_array_equal(ds_eq_1.train.sample_weights, ds_eq_2.train.sample_weights)

    # Equal-issuer weighting gives dual-listed TCS exact same total train weight as single-listed INFY
    tcs_weight = float(
        sum(w for w, iss in zip(ds_eq_1.train.sample_weights, ds_eq_1.train.issuer_keys) if iss == "TCS")
    )
    infy_weight = float(
        sum(w for w, iss in zip(ds_eq_1.train.sample_weights, ds_eq_1.train.issuer_keys) if iss == "INFY")
    )
    assert tcs_weight == pytest.approx(infy_weight, rel=1e-12)
    assert float(np.sum(ds_eq_1.train.sample_weights)) == pytest.approx(ds_eq_1.train.sample_count)
    assert len(ds_eq_1.train.target_dates) == len(
        set(zip(ds_eq_1.train.stock_keys, ds_eq_1.train.target_dates))
    )

    # Inverse-stock-count equalizes total weight per stock listing
    ds_stk = prepare_shared_dataset(
        panel, config=SharedDatasetConfig(weighting_strategy="inverse_stock_count")
    )
    stock_totals = {
        k: sum(w for w, sk in zip(ds_stk.train.sample_weights, ds_stk.train.stock_keys) if sk == k)
        for k in set(ds_stk.train.stock_keys)
    }
    expected_per_stock = ds_stk.train.sample_count / len(stock_totals)
    for total in stock_totals.values():
        assert total == pytest.approx(expected_per_stock, rel=1e-12)

    # Uniform weighting sets every sample weight to 1.0
    uniform = compute_sample_weights(
        ds_eq_1.train.stock_keys, ds_eq_1.train.issuer_keys, strategy="uniform"
    )
    np.testing.assert_array_equal(uniform, np.ones(ds_eq_1.train.sample_count))


def test_validation_rejects_empty_insufficient_invalid_dates_and_nonfinite() -> None:
    panel = _build_synthetic_panel(seq_len=15, num_days=140, include_tcs_dual_listing=False)

    # Insufficient total dates (< 3 unique dates)
    tiny_panel = MultiStockSequencePanel(
        feature_columns=panel.feature_columns,
        sequence_length=panel.sequence_length,
        X=panel.X[:2],
        y=panel.y[:2],
        origin_closes=panel.origin_closes[:2],
        origin_dates=panel.origin_dates[:2],
        target_dates=panel.target_dates[:2],
        stock_keys=panel.stock_keys[:2],
        issuer_symbols=panel.issuer_symbols[:2],
        exchanges=panel.exchanges[:2],
        included_stock_keys=(panel.included_stock_keys[0],),
        skipped_stocks={},
    )
    with pytest.raises(InsufficientHistoricalDataError):
        prepare_shared_dataset(tiny_panel)

    # Holding out all issuers leaves no training issuers
    with pytest.raises(InsufficientHistoricalDataError, match="No known training issuers"):
        prepare_shared_dataset(
            panel,
            config=SharedDatasetConfig(
                tuning_unseen_issuers=("RELIANCE", "TCS"),
                final_unseen_issuers=("INFY", "SBIN"),
            ),
        )

    # Absent unseen issuer rejected
    with pytest.raises(MLDataValidationError, match="not present"):
        prepare_shared_dataset(panel, config=SharedDatasetConfig(final_unseen_issuers=("WIPRO",)))

    # Invalid chronological date (origin_date >= target_date)
    bad_origins = (panel.target_dates[0], *panel.origin_dates[1:])
    with pytest.raises(MLDataValidationError, match="Chronological invariant violated"):
        prepare_shared_dataset(replace(panel, origin_dates=bad_origins))

    # NaN / Inf / boolean / non-positive origin_close rejected
    nan_X = panel.X.copy()
    nan_X[0, 0, 0] = float("nan")
    with pytest.raises(MLDataValidationError, match="NaN or infinite"):
        prepare_shared_dataset(replace(panel, X=nan_X))

    inf_y = panel.y.copy()
    inf_y[0] = float("inf")
    with pytest.raises(MLDataValidationError, match="NaN or infinite"):
        prepare_shared_dataset(replace(panel, y=inf_y))

    bad_closes = panel.origin_closes.copy()
    bad_closes[0] = 0.0
    with pytest.raises(MLDataValidationError, match="strictly positive"):
        prepare_shared_dataset(replace(panel, origin_closes=bad_closes))

    with pytest.raises(MLDataValidationError, match="boolean"):
        SharedFeatureScaler(feature_names=("a",)).fit(np.array([[True], [False]]))


def test_local_sqlite_read_only_shared_dataset_smoke_test() -> None:
    db_path = Path("stocksense.db")
    if not db_path.is_file():
        pytest.skip("stocksense.db not present in workspace")

    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        frames: list[tuple[str, str | None, pd.DataFrame]] = []
        for stock_id, symbol, exchange in cur.execute(
            "SELECT id, symbol, exchange FROM stocks ORDER BY id"
        ).fetchall():
            rows = cur.execute(
                "SELECT date, open, high, low, close, volume "
                "FROM historical_prices WHERE stock_id = ? ORDER BY date",
                (stock_id,),
            ).fetchall()
            frames.append(
                (symbol, exchange, pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"]))
            )
    finally:
        con.close()

    panel = build_multi_stock_sequence_panel(
        frames,
        config=SharedFeatureConfig(sequence_length=DEFAULT_SEQUENCE_LENGTH),
        skip_insufficient=True,
    )
    # Plumbing smoke test only: 4 unique issuers cannot demonstrate general unseen-stock generalization,
    # but confirms BSE__TCS + NSE__TCS are held out together cleanly with zero leakage.
    ds = prepare_shared_dataset(
        panel,
        config=SharedDatasetConfig(
            scaler_method="robust",
            weighting_strategy="equal_issuer",
            final_unseen_issuers=("TCS",),
        ),
    )

    assert ds.metadata.train_issuers == ("INFY", "RELIANCE", "SBIN")
    assert ds.metadata.issuer_to_stocks["TCS"] == ("BSE__TCS", "NSE__TCS")
    assert ds.metadata.skipped_stocks.keys() == {"BSE__RELIANCE"}
    assert ds.unseen_final_test is not None
    assert set(ds.unseen_final_test.stock_keys) == {"NSE__TCS", "BSE__TCS"}
    assert ds.train.sample_count > 0 and ds.validation.sample_count > 0 and ds.test_known_issuers.sample_count > 0
    assert ds.metadata.train_target_end_date < ds.metadata.validation_target_start_date
    assert ds.metadata.validation_target_end_date < ds.metadata.test_target_start_date
    assert min(ds.unseen_final_test.target_dates) >= ds.metadata.test_target_start_date
