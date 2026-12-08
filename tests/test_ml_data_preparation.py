"""Comprehensive offline tests for Phase 4.1 ML data preparation & dataset engineering."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from backend.data.exceptions import InvalidSymbolError, UnsupportedExchangeError
from backend.data.repository import get_or_create_stock, upsert_historical_prices
from backend.ml import (
    ALTERNATIVE_SEQUENCE_LENGTH,
    DEFAULT_SEQUENCE_LENGTH,
    FEATURE_COLUMNS,
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
    MLDatasetConfig,
    ScalerUsageError,
    StockIdentity,
    StockMinMaxScaler,
    StockNotFoundForMLError,
    compute_chronological_split_sizes,
    generate_time_series_sequences,
    prepare_feature_dataframe,
    prepare_stock_dataset_from_dataframe,
    prepare_stock_dataset_from_db,
)


def _synthetic_ohlcv_df(
    num_days: int = 200,
    *,
    base_price: float = 1500.0,
    slope: float = 3.2,
    start_date: str = "2024-01-01",
    phase_shift: float = 0.0,
) -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        oscillation = math.sin((idx + phase_shift) * 0.25) * 18.0 + ((idx % 7) - 3) * 2.5
        close = base_price + idx * slope + oscillation
        open_p = close - 3.5 + ((idx % 3) - 1) * 1.2
        high = max(open_p, close) + 7.5
        low = min(open_p, close) - 6.5
        volume = 900000 + (idx * 2500) + ((idx % 5) * 15000)
        rows.append(
            {
                "date": ts,
                "open": round(open_p, 4),
                "high": round(high, 4),
                "low": round(low, 4),
                "close": round(close, 4),
                "volume": int(volume),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 11.1 Data validation & warm-up handling tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutator",
    [
        lambda df: df.drop(columns=["volume"]),
        lambda df: df.drop(columns=["open"]),
        lambda df: df.iloc[0:0],
        lambda df: df.assign(date=["not-a-date"] + df["date"].iloc[1:].tolist()),
        lambda df: pd.concat([df, df.iloc[[10]]], ignore_index=True),
        lambda df: df.assign(close=[float("nan") if i == 15 else v for i, v in enumerate(df["close"])]),
        lambda df: df.assign(high=[float("inf") if i == 15 else v for i, v in enumerate(df["high"])]),
        lambda df: df.assign(close=[True if i == 15 else v for i, v in enumerate(df["close"])]),
        lambda df: df.assign(volume=[-10 if i == 15 else v for i, v in enumerate(df["volume"])]),
        lambda df: df.assign(high=[df["low"].iloc[i] - 1.0 if i == 15 else v for i, v in enumerate(df["high"])]),
        lambda df: df.assign(close=[0.0 if i == 15 else v for i, v in enumerate(df["close"])]),
    ],
)
def test_validation_rejects_invalid_ohlcv_dates_types_and_missing_values(
    mutator: Any,
) -> None:
    df = _synthetic_ohlcv_df(160)
    bad_df = mutator(df)
    cfg = MLDatasetConfig(sequence_length=60)
    with pytest.raises(MLDataValidationError):
        prepare_feature_dataframe(bad_df, config=cfg)


def test_unsorted_input_is_sorted_chronologically_and_warmup_rows_trimmed_cleanly() -> None:
    df = _synthetic_ohlcv_df(160)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    shuffled_copy = shuffled.copy(deep=True)
    cfg = MLDatasetConfig()

    usable, raw_count, warmup_dropped = prepare_feature_dataframe(shuffled, config=cfg)

    pd.testing.assert_frame_equal(shuffled, shuffled_copy)
    assert raw_count == 160
    # Longest Phase 3 warm-up is SMA 50 (49 leading NaN rows) -> trimmed cleanly without fabrication
    assert warmup_dropped == 49
    assert len(usable) == 111
    assert usable["date"].is_monotonic_increasing
    assert usable[list(FEATURE_COLUMNS)].notna().all().all()


def test_missing_indicator_column_and_insufficient_history_rejected() -> None:
    df = _synthetic_ohlcv_df(160)
    bad_cfg = MLDatasetConfig(
        feature_columns=("open", "high", "low", "close", "volume", "missing_indicator"),
        target_column="close",
    )
    with pytest.raises(MLDataValidationError, match="missing_indicator"):
        prepare_feature_dataframe(df, config=bad_cfg)

    # Fewer than 50 raw bars -> cannot complete SMA 50 warm-up
    short_df = _synthetic_ohlcv_df(40)
    with pytest.raises(InsufficientHistoricalDataError):
        prepare_stock_dataset_from_dataframe(short_df, symbol="INFY", exchange="NSE")

    # 120 raw bars -> 71 usable post-warmup rows, insufficient for default 90-day 3-way split
    medium_df = _synthetic_ohlcv_df(120)
    with pytest.raises(InsufficientHistoricalDataError):
        prepare_stock_dataset_from_dataframe(medium_df, symbol="INFY", exchange="NSE")


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"sequence_length": 0},
        {"sequence_length": True},
        {"train_ratio": 0.6, "validation_ratio": 0.2, "test_ratio": 0.1},
        {"train_ratio": 0.0, "validation_ratio": 0.5, "test_ratio": 0.5},
        {"feature_columns": ()},
        {"feature_columns": ("close", "close")},
        {"feature_columns": ("open", "high"), "target_column": "close"},
        {"feature_range": (1.0, 0.0)},
    ],
)
def test_invalid_ml_dataset_config_rejected(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(MLConfigurationError):
        MLDatasetConfig(**bad_kwargs)


# ---------------------------------------------------------------------------
# 11.2 Normalization & leakage prevention tests
# ---------------------------------------------------------------------------


def test_scalers_fit_on_training_only_and_mutating_val_test_does_not_leak() -> None:
    df_base = _synthetic_ohlcv_df(220, base_price=1200.0, slope=2.5)
    cfg = MLDatasetConfig(sequence_length=DEFAULT_SEQUENCE_LENGTH)

    ds_base = prepare_stock_dataset_from_dataframe(
        df_base, symbol="RELIANCE", exchange="NSE", config=cfg
    )

    # Mutate every observation AFTER the training target boundary (validation & test territory)
    first_val_target_date = ds_base.validation.target_dates[0]
    df_shock = df_base.copy()
    mask_after_train = df_shock["date"].dt.date >= first_val_target_date
    df_shock.loc[mask_after_train, ["open", "high", "low", "close"]] *= 10.0
    df_shock.loc[mask_after_train, "volume"] *= 20

    ds_shock = prepare_stock_dataset_from_dataframe(
        df_shock, symbol="RELIANCE", exchange="NSE", config=cfg
    )

    # Validation/test shocks must NEVER change feature/target scalers or training splits
    assert ds_base.feature_scaler.n_samples_seen_ == ds_base.train.sample_count + cfg.sequence_length - 1
    assert ds_base.target_scaler.n_samples_seen_ == ds_base.train.sample_count

    np.testing.assert_allclose(ds_base.feature_scaler.data_min_, ds_shock.feature_scaler.data_min_)
    np.testing.assert_allclose(ds_base.feature_scaler.data_max_, ds_shock.feature_scaler.data_max_)
    np.testing.assert_allclose(ds_base.target_scaler.data_min_, ds_shock.target_scaler.data_min_)
    np.testing.assert_allclose(ds_base.target_scaler.data_max_, ds_shock.target_scaler.data_max_)
    np.testing.assert_allclose(ds_base.train.X, ds_shock.train.X)
    np.testing.assert_allclose(ds_base.train.y, ds_shock.train.y)

    # Scaled test targets exceed 1.0 when test closes exceed training max (proving no test leakage)
    assert ds_shock.test.y.max() > 1.0


def test_target_scaler_inverse_transform_and_guards() -> None:
    df = _synthetic_ohlcv_df(200, base_price=2200.0, slope=4.0)
    ds = prepare_stock_dataset_from_dataframe(
        df, symbol="TCS", exchange="NSE", config=MLDatasetConfig(sequence_length=60)
    )

    # Inverse-transformed train/val/test targets must match original closing prices exactly
    df_indexed = df.set_index(df["date"].dt.date)["close"]
    for split in (ds.train, ds.validation, ds.test):
        reconstructed = ds.target_scaler.inverse_transform(split.y, identity=ds.identity)
        expected = np.array([df_indexed[d] for d in split.target_dates], dtype=np.float64)
        np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-10)

    # Refitting an already fitted scaler must fail loudly
    with pytest.raises(ScalerUsageError):
        ds.feature_scaler.fit(np.ones((5, len(FEATURE_COLUMNS))), identity=ds.identity)

    # Unfitted scaler cannot transform/inverse_transform
    unfitted = StockMinMaxScaler(identity=ds.identity, role="target", feature_names=("close",))
    with pytest.raises(ScalerUsageError):
        unfitted.transform(np.array([[100.0]]))
    with pytest.raises(ScalerUsageError):
        unfitted.inverse_transform(np.array([0.5]))

    # Invalid values (NaN / Inf / bool) rejected by transform
    with pytest.raises(MLDataValidationError):
        ds.target_scaler.transform(np.array([[float("nan")]]), identity=ds.identity)
    with pytest.raises(MLDataValidationError):
        ds.target_scaler.transform(np.array([[float("inf")]]), identity=ds.identity)
    with pytest.raises(MLDataValidationError):
        ds.target_scaler.transform(np.array([[True]]), identity=ds.identity)


def test_constant_column_scaler_does_not_divide_by_zero() -> None:
    identity = StockIdentity.from_symbol("WIPRO", exchange="NSE")
    scaler = StockMinMaxScaler(identity=identity, role="feature", feature_names=("flat", "varying"))
    scaler.fit(np.array([[100.0, 10.0], [100.0, 20.0]]), identity=identity)
    scaled = scaler.transform(np.array([[100.0, 15.0]]), identity=identity)
    assert np.isfinite(scaled).all()
    np.testing.assert_allclose(scaled, np.array([[0.0, 0.5]]))
    restored = scaler.inverse_transform(scaled, identity=identity)
    np.testing.assert_allclose(restored, np.array([[100.0, 15.0]]))


# ---------------------------------------------------------------------------
# 11.3 Sequence generation tests (90-day default, 60-day alt, custom)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [DEFAULT_SEQUENCE_LENGTH, ALTERNATIVE_SEQUENCE_LENGTH, 30])
def test_sequence_generation_supports_90_60_and_custom_windows_with_exact_alignment(
    seq_len: int,
) -> None:
    df = _synthetic_ohlcv_df(220, base_price=1000.0, slope=3.0)
    cfg = MLDatasetConfig(sequence_length=seq_len)
    ds = prepare_stock_dataset_from_dataframe(df, symbol="HDFCBANK", exchange="NSE", config=cfg)

    expected_total = ds.metadata.usable_row_count - seq_len
    assert ds.metadata.total_samples == expected_total
    assert ds.train.X.shape == (ds.train.sample_count, seq_len, len(FEATURE_COLUMNS))
    assert ds.validation.X.shape == (ds.validation.sample_count, seq_len, len(FEATURE_COLUMNS))
    assert ds.test.X.shape == (ds.test.sample_count, seq_len, len(FEATURE_COLUMNS))
    assert ds.train.y.shape == (ds.train.sample_count,)

    # Verify exact sequence/target alignment against the underlying usable feature matrix
    usable_df, _, _ = prepare_feature_dataframe(df, config=cfg)
    usable_dates = tuple(pd.Timestamp(d).date() for d in usable_df["date"])
    scaled_features = ds.feature_scaler.transform(
        usable_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64), identity=ds.identity
    )
    scaled_targets = ds.target_scaler.transform(
        usable_df[["close"]].to_numpy(dtype=np.float64), identity=ds.identity
    ).ravel()

    # Check first train, first validation, and last test samples explicitly
    for sample_global_idx, split, local_idx in (
        (0, ds.train, 0),
        (ds.train.sample_count, ds.validation, 0),
        (expected_total - 1, ds.test, ds.test.sample_count - 1),
    ):
        np.testing.assert_allclose(
            split.X[local_idx],
            scaled_features[sample_global_idx : sample_global_idx + seq_len],
        )
        assert split.y[local_idx] == pytest.approx(scaled_targets[sample_global_idx + seq_len])
        assert split.origin_dates[local_idx] == usable_dates[sample_global_idx + seq_len - 1]
        assert split.target_dates[local_idx] == usable_dates[sample_global_idx + seq_len]
        assert split.origin_dates[local_idx] < split.target_dates[local_idx]


def test_sequence_generator_rejects_insufficient_or_non_increasing_dates() -> None:
    dates = [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)]
    feats = np.ones((3, 2), dtype=np.float64)
    targets = np.ones(3, dtype=np.float64)

    with pytest.raises(InsufficientHistoricalDataError):
        generate_time_series_sequences(feats, targets, dates, sequence_length=3)

    with pytest.raises(MLDataValidationError):
        generate_time_series_sequences(
            feats,
            targets,
            [date(2025, 1, 3), date(2025, 1, 2), date(2025, 1, 4)],
            sequence_length=1,
        )


# ---------------------------------------------------------------------------
# 11.4 Chronological 70/15/15 & custom splitting tests
# ---------------------------------------------------------------------------


def test_chronological_splitting_boundaries_and_custom_ratios() -> None:
    df = _synthetic_ohlcv_df(250, base_price=1800.0, slope=2.0)

    # Default 70/15/15 with 90-day lookback: 250 - 49 warmup = 201 usable -> 111 samples
    ds = prepare_stock_dataset_from_dataframe(df, symbol="ICICIBANK", exchange="NSE")
    assert ds.metadata.total_samples == 111
    assert ds.train.sample_count == int(111 * 0.70)  # 77
    assert ds.validation.sample_count == int(111 * 0.15)  # 16
    assert ds.test.sample_count == 111 - 77 - 16  # 18

    # Strict chronological ordering without overlap across target dates
    assert ds.train.target_dates[-1] < ds.validation.target_dates[0]
    assert ds.validation.target_dates[-1] < ds.test.target_dates[0]
    assert set(ds.train.target_dates).isdisjoint(ds.validation.target_dates)
    assert set(ds.validation.target_dates).isdisjoint(ds.test.target_dates)
    assert set(ds.train.target_dates).isdisjoint(ds.test.target_dates)

    # Validation sample 0 uses preceding historical observations up to train's last target date
    assert ds.validation.origin_dates[0] == ds.train.target_dates[-1]
    assert ds.test.origin_dates[0] == ds.validation.target_dates[-1]

    # Scaler fit date bounds precede validation/test target windows
    assert ds.metadata.scaler_fit_feature_end_date == ds.train.origin_dates[-1]
    assert ds.metadata.scaler_fit_target_start_date == ds.train.target_dates[0]
    assert ds.metadata.scaler_fit_target_end_date == ds.train.target_dates[-1]
    assert ds.metadata.scaler_fit_target_end_date < ds.validation.target_dates[0]

    # Configurable custom split ratios (80/10/10)
    custom_cfg = MLDatasetConfig(
        sequence_length=60,
        train_ratio=0.80,
        validation_ratio=0.10,
        test_ratio=0.10,
    )
    t_cnt, v_cnt, te_cnt = compute_chronological_split_sizes(100, custom_cfg)
    assert (t_cnt, v_cnt, te_cnt) == (80, 10, 10)


# ---------------------------------------------------------------------------
# 11.5 Stock / exchange isolation & SQLite repository integration tests
# ---------------------------------------------------------------------------


def test_dynamic_stock_and_nse_bse_isolation() -> None:
    df_rel_nse = _synthetic_ohlcv_df(200, base_price=2500.0, slope=5.0, phase_shift=0.0)
    df_tcs_nse = _synthetic_ohlcv_df(200, base_price=4000.0, slope=-2.0, phase_shift=1.5)
    df_rel_bse = _synthetic_ohlcv_df(200, base_price=2495.0, slope=4.8, phase_shift=0.7)
    df_532540_bse = _synthetic_ohlcv_df(200, base_price=4010.0, slope=1.5, phase_shift=2.2)

    cfg = MLDatasetConfig(sequence_length=60)
    ds_rel_nse = prepare_stock_dataset_from_dataframe(
        df_rel_nse, symbol="RELIANCE", exchange="NSE", config=cfg
    )
    ds_tcs_nse = prepare_stock_dataset_from_dataframe(
        df_tcs_nse, symbol="TCS", exchange="NSE", config=cfg
    )
    ds_rel_bse = prepare_stock_dataset_from_dataframe(
        df_rel_bse, symbol="RELIANCE", exchange="BSE", config=cfg
    )
    ds_532540_bse = prepare_stock_dataset_from_dataframe(
        df_532540_bse, symbol="532540", exchange="BSE", config=cfg
    )

    identities = [ds.identity.model_key for ds in (ds_rel_nse, ds_tcs_nse, ds_rel_bse, ds_532540_bse)]
    assert identities == ["NSE__RELIANCE", "NSE__TCS", "BSE__RELIANCE", "BSE__532540"]
    assert len(set(identities)) == 4

    # Independent scalers: applying RELIANCE.NS's scaler to RELIANCE.BO or TCS.NS must fail
    with pytest.raises(ScalerUsageError):
        ds_rel_nse.target_scaler.inverse_transform(ds_rel_bse.test.y, identity=ds_rel_bse.identity)
    with pytest.raises(ScalerUsageError):
        ds_rel_nse.feature_scaler.transform(
            np.ones((2, len(FEATURE_COLUMNS))), identity=ds_tcs_nse.identity
        )

    # Serialization round-trip retains exact stock identity and fitted bounds
    restored = StockMinMaxScaler.from_dict(ds_rel_nse.target_scaler.to_dict())
    assert restored.identity == ds_rel_nse.identity
    np.testing.assert_allclose(restored.data_min_, ds_rel_nse.target_scaler.data_min_)
    np.testing.assert_allclose(restored.scale_, ds_rel_nse.target_scaler.scale_)

    # Arbitrary non-whitelisted Indian ticker works; non-Indian tickers rejected
    arbitrary = StockIdentity.from_symbol("ZOMATO", exchange="NSE")
    assert arbitrary.yahoo_symbol == "ZOMATO.NS"
    with pytest.raises(UnsupportedExchangeError):
        StockIdentity.from_symbol("AAPL", exchange="NASDAQ")
    with pytest.raises(InvalidSymbolError):
        StockIdentity.from_symbol("RELIANCE")


def test_prepare_stock_dataset_from_db_offline_and_missing_stock(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbidden_yahoo(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ML dataset preparation must not call Yahoo Finance.")

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _forbidden_yahoo)

    with pytest.raises(StockNotFoundForMLError):
        prepare_stock_dataset_from_db(db_session, symbol="RELIANCE", exchange="NSE")

    df = _synthetic_ohlcv_df(210, base_price=1400.0, slope=3.0)
    stock, _ = get_or_create_stock(db_session, "SBIN", exchange="NSE")
    upsert_historical_prices(db_session, stock, df)

    ds = prepare_stock_dataset_from_db(
        db_session,
        symbol="SBIN",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=90),
    )
    assert ds.identity == StockIdentity(exchange="NSE", symbol="SBIN", yahoo_symbol="SBIN.NS")
    assert ds.metadata.raw_row_count == 210
    assert ds.metadata.warmup_rows_dropped == 49
    assert ds.metadata.usable_row_count == 161
    assert ds.metadata.total_samples == 71
    assert ds.train.X.shape[1:] == (90, len(FEATURE_COLUMNS))
    assert ds.metadata.to_dict()["model_key"] == "NSE__SBIN"
