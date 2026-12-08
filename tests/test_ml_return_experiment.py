"""Focused offline tests for Phase 5.4 percentage-return LSTM target experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.ml import (
    DEFAULT_RETURN_EXPERIMENT_ARTIFACT_ROOT,
    TARGET_FORMULAS,
    TARGET_RECONSTRUCTION_FORMULAS,
    TARGET_TYPE_CLOSE,
    TARGET_TYPE_PCT_RETURN,
    ArtifactPersistenceError,
    MLConfigurationError,
    MLDataValidationError,
    MLDatasetConfig,
    ModelEvaluationError,
    StockIdentity,
    TrainingConfig,
    compute_next_day_pct_returns,
    evaluate_stock_lstm_model,
    load_stock_model_artifact,
    prepare_stock_dataset_from_dataframe,
    reconstruct_close_from_pct_return,
    train_stock_lstm_model,
    update_stock_artifact_evaluation_metadata,
)


def _synthetic_ohlcv_df(
    num_days: int = 200,
    *,
    base_price: float = 1400.0,
    slope: float = 2.0,
    phase_shift: float = 0.0,
) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        oscillation = math.sin((idx + phase_shift) * 0.25) * 18.0
        close = base_price + idx * slope + oscillation
        open_p = close - 2.0
        high = max(open_p, close) + 6.0
        low = min(open_p, close) - 6.0
        volume = 750000 + (idx * 1200)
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


class _DummyReturnModel:
    """Predicts a constant scaled return value matching any given batch size."""

    def __init__(self, constant_scaled_value: float) -> None:
        self.constant_scaled_value = float(constant_scaled_value)

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        return np.full((x.shape[0], 1), self.constant_scaled_value, dtype=np.float64)


def test_percentage_return_calculation_and_close_reconstruction() -> None:
    closes = np.array([100.0, 105.0, 99.75, 110.0], dtype=np.float64)
    returns = compute_next_day_pct_returns(closes)

    expected = np.array([0.0, 0.05, (99.75 - 105.0) / 105.0, (110.0 - 99.75) / 99.75])
    assert returns.shape == closes.shape
    assert np.allclose(returns, expected, atol=1e-12)

    reconstructed = reconstruct_close_from_pct_return(closes[:-1], returns[1:])
    assert np.allclose(reconstructed, closes[1:], atol=1e-12)


@pytest.mark.parametrize(
    "bad_closes",
    [
        np.array([100.0]),
        np.array([100.0, 0.0, 105.0]),
        np.array([0.0, 100.0, 105.0]),
        np.array([100.0, -50.0, 105.0]),
        np.array([100.0, np.nan, 105.0]),
        np.array([100.0, np.inf, 105.0]),
        np.array([True, False, True]),
    ],
)
def test_invalid_and_non_finite_return_inputs_are_rejected(bad_closes: np.ndarray) -> None:
    with pytest.raises(MLDataValidationError):
        compute_next_day_pct_returns(bad_closes)


@pytest.mark.parametrize(
    ("bad_close", "bad_ret"),
    [
        (np.array([100.0, 105.0]), np.array([0.01])),
        (np.array([0.0, 100.0]), np.array([0.01, 0.02])),
        (np.array([-10.0, 100.0]), np.array([0.01, 0.02])),
        (np.array([100.0, 105.0]), np.array([0.01, np.nan])),
        (np.array([100.0, 105.0]), np.array([0.01, np.inf])),
        (np.array([True, False]), np.array([0.01, 0.02])),
    ],
)
def test_invalid_reconstruction_inputs_are_rejected(
    bad_close: np.ndarray, bad_ret: np.ndarray
) -> None:
    with pytest.raises(MLDataValidationError):
        reconstruct_close_from_pct_return(bad_close, bad_ret)


def test_invalid_target_type_raises_configuration_error() -> None:
    with pytest.raises(MLConfigurationError):
        MLDatasetConfig(sequence_length=20, target_type="log_return")


def test_return_dataset_alignment_matches_raw_close_dates_and_chronology() -> None:
    df = _synthetic_ohlcv_df(190, base_price=1500.0, slope=3.0)
    raw_ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="TCS",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=30, target_type=TARGET_TYPE_CLOSE),
    )
    ret_ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="TCS",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=30, target_type=TARGET_TYPE_PCT_RETURN),
    )

    assert ret_ds.metadata.target_type == TARGET_TYPE_PCT_RETURN
    assert ret_ds.target_scaler.feature_names == (TARGET_TYPE_PCT_RETURN,)
    assert ret_ds.train.sample_count == raw_ds.train.sample_count
    assert ret_ds.validation.sample_count == raw_ds.validation.sample_count
    assert ret_ds.test.sample_count == raw_ds.test.sample_count

    assert ret_ds.train.origin_dates == raw_ds.train.origin_dates
    assert ret_ds.train.target_dates == raw_ds.train.target_dates
    assert ret_ds.validation.origin_dates == raw_ds.validation.origin_dates
    assert ret_ds.validation.target_dates == raw_ds.validation.target_dates
    assert ret_ds.test.origin_dates == raw_ds.test.origin_dates
    assert ret_ds.test.target_dates == raw_ds.test.target_dates

    # Verify chronological ordering and causal lookback preservation across splits
    assert ret_ds.train.target_dates[-1] < ret_ds.validation.target_dates[0]
    assert ret_ds.validation.target_dates[-1] < ret_ds.test.target_dates[0]
    assert np.allclose(ret_ds.validation.X[0, :-1, :], ret_ds.train.X[-1, 1:, :], atol=1e-12)
    assert np.allclose(ret_ds.test.X[0, :-1, :], ret_ds.validation.X[-1, 1:, :], atol=1e-12)

    # Verify every test return equals consecutive (Close(t+1) - Close(t)) / Close(t)
    raw_test_actual = raw_ds.target_scaler.inverse_transform(raw_ds.test.y, identity=raw_ds.identity)
    close_idx = ret_ds.config.feature_columns.index("close")
    last_closes = ret_ds.feature_scaler.inverse_transform(
        ret_ds.test.X[:, -1, :], identity=ret_ds.identity
    )[:, close_idx]
    ret_actual = ret_ds.target_scaler.inverse_transform(ret_ds.test.y, identity=ret_ds.identity)

    expected_returns = (raw_test_actual - last_closes) / last_closes
    assert np.allclose(ret_actual, expected_returns, atol=1e-12)
    assert np.allclose(last_closes * (1.0 + ret_actual), raw_test_actual, atol=1e-9)


def test_training_only_target_scaler_fitting_and_zero_leakage() -> None:
    df_base = _synthetic_ohlcv_df(190, base_price=1200.0, slope=1.5)
    df_perturbed = df_base.copy()
    # Perturb only late test closing prices well into the test region
    df_perturbed.loc[df_perturbed.index[-15:], "close"] = (
        df_perturbed.loc[df_perturbed.index[-15:], "close"] * 1.45
    )
    df_perturbed.loc[df_perturbed.index[-15:], "high"] = (
        df_perturbed.loc[df_perturbed.index[-15:], "close"] + 10.0
    )

    cfg = MLDatasetConfig(sequence_length=30, target_type=TARGET_TYPE_PCT_RETURN)
    ds_base = prepare_stock_dataset_from_dataframe(df_base, symbol="INFY", exchange="NSE", config=cfg)
    ds_pert = prepare_stock_dataset_from_dataframe(df_perturbed, symbol="INFY", exchange="NSE", config=cfg)

    assert np.allclose(ds_base.target_scaler.data_min_, ds_pert.target_scaler.data_min_, atol=1e-12)
    assert np.allclose(ds_base.target_scaler.data_max_, ds_pert.target_scaler.data_max_, atol=1e-12)
    assert np.allclose(ds_base.feature_scaler.data_min_, ds_pert.feature_scaler.data_min_, atol=1e-12)
    assert np.allclose(ds_base.feature_scaler.data_max_, ds_pert.feature_scaler.data_max_, atol=1e-12)
    assert ds_base.target_scaler.n_samples_seen_ == ds_base.train.sample_count
    assert np.allclose(ds_base.train.y, ds_pert.train.y, atol=1e-12)


def test_zero_return_model_reproduces_persistence_baseline_and_evaluates_returns() -> None:
    df = _synthetic_ohlcv_df(190, base_price=2200.0, slope=2.5)
    ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="RELIANCE",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=30, target_type=TARGET_TYPE_PCT_RETURN),
    )

    scaled_zero = float(ds.target_scaler.transform(np.array([[0.0]]), identity=ds.identity)[0, 0])
    eval_res = evaluate_stock_lstm_model(_DummyReturnModel(scaled_zero), ds)

    assert eval_res.target_type == TARGET_TYPE_PCT_RETURN
    assert eval_res.lstm_return_metrics is not None
    assert eval_res.baseline_return_metrics is not None
    assert eval_res.lstm_metrics.sample_count == ds.test.sample_count

    for rec in eval_res.records:
        assert math.isclose(rec.predicted_close_inr, rec.baseline_close_inr, rel_tol=1e-9, abs_tol=1e-9)

    assert math.isclose(eval_res.lstm_metrics.rmse_inr, eval_res.baseline_metrics.rmse_inr, rel_tol=1e-9)
    assert math.isclose(eval_res.lstm_metrics.mae_inr, eval_res.baseline_metrics.mae_inr, rel_tol=1e-9)
    assert math.isclose(eval_res.lstm_return_metrics.rmse, eval_res.baseline_return_metrics.rmse, rel_tol=1e-9)
    assert math.isclose(eval_res.lstm_return_metrics.mae, eval_res.baseline_return_metrics.mae, rel_tol=1e-9)


def test_return_experiment_training_artifact_save_reload_and_exchange_isolation(
    tmp_path: Path,
) -> None:
    nse_df = _synthetic_ohlcv_df(190, base_price=2500.0, slope=1.8, phase_shift=0.0)
    bse_df = _synthetic_ohlcv_df(190, base_price=2520.0, slope=-1.2, phase_shift=2.0)

    ds_cfg = MLDatasetConfig(sequence_length=25, target_type=TARGET_TYPE_PCT_RETURN)
    ds_nse = prepare_stock_dataset_from_dataframe(nse_df, symbol="TCS", exchange="NSE", config=ds_cfg)
    ds_bse = prepare_stock_dataset_from_dataframe(bse_df, symbol="TCS", exchange="BSE", config=ds_cfg)

    exp_root = tmp_path / "models_return_experiment"
    train_cfg = TrainingConfig(
        epochs=2,
        batch_size=16,
        lstm_units_first=16,
        lstm_units_second=8,
        dropout_rate=0.1,
        early_stopping_patience=2,
        sequence_length=25,
        random_seed=42,
        shuffle_training_batches=False,
        artifact_root=exp_root,
        model_version="v1_pct_return",
    )

    res_nse = train_stock_lstm_model(ds_nse, config=train_cfg)
    res_bse = train_stock_lstm_model(ds_bse, config=train_cfg)

    assert res_nse.artifact_dir == exp_root / "NSE" / "TCS"
    assert res_bse.artifact_dir == exp_root / "BSE" / "TCS"
    assert not (tmp_path / "models").exists()
    assert DEFAULT_RETURN_EXPERIMENT_ARTIFACT_ROOT == Path("artifacts/models_return_experiment")

    eval_nse = evaluate_stock_lstm_model(res_nse.model, ds_nse)
    meta_path = update_stock_artifact_evaluation_metadata(
        ds_nse.identity,
        eval_nse,
        artifact_root=exp_root,
    )
    assert meta_path == res_nse.metadata_path

    loaded_nse = load_stock_model_artifact(ds_nse.identity, artifact_root=exp_root)
    assert loaded_nse.identity.model_key == "NSE__TCS"
    assert loaded_nse.metadata["target_type"] == TARGET_TYPE_PCT_RETURN
    assert loaded_nse.metadata["target_formula"] == TARGET_FORMULAS[TARGET_TYPE_PCT_RETURN]
    assert loaded_nse.metadata["reconstruction_formula"] == TARGET_RECONSTRUCTION_FORMULAS[TARGET_TYPE_PCT_RETURN]
    assert loaded_nse.metadata["dataset_metadata"]["target_type"] == TARGET_TYPE_PCT_RETURN
    assert loaded_nse.metadata["test_dates"] == [d.isoformat() for d in ds_nse.test.target_dates]
    assert "lstm_return_metrics" in loaded_nse.metadata["evaluation_metrics"]

    # Reloaded model reproduces identical predictions and passes checksum
    in_mem_preds = np.asarray(res_nse.model.predict(ds_nse.test.X, verbose=0), dtype=np.float64)
    reloaded_preds = np.asarray(loaded_nse.model.predict(ds_nse.test.X, verbose=0), dtype=np.float64)
    assert np.allclose(in_mem_preds, reloaded_preds, atol=1e-7)

    eval_reloaded = evaluate_stock_lstm_model(loaded_nse.model, ds_nse)
    assert math.isclose(eval_reloaded.lstm_metrics.rmse_inr, eval_nse.lstm_metrics.rmse_inr, rel_tol=1e-9)

    # Checksum tampering is caught on reload
    res_nse.model_path.write_bytes(res_nse.model_path.read_bytes() + b"\x00")
    with pytest.raises(ArtifactPersistenceError, match="checksum"):
        load_stock_model_artifact(ds_nse.identity, artifact_root=exp_root)

    # BSE identity rejects NSE evaluation metadata update
    with pytest.raises(ArtifactPersistenceError):
        update_stock_artifact_evaluation_metadata(
            StockIdentity.from_symbol("TCS", exchange="BSE"),
            eval_nse,
            artifact_root=exp_root,
        )
