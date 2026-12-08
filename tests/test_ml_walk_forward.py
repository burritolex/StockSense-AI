"""Offline tests for Phase 5.5 expanding-window walk-forward robustness validation."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.ml import (
    DEFAULT_WALK_FORWARD_ARTIFACT_ROOT,
    TARGET_TYPE_CLOSE,
    TARGET_TYPE_PCT_RETURN,
    ArtifactPersistenceError,
    BacktestRecord,
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataPreparationError,
    MLDatasetConfig,
    ModelEvaluationError,
    StockIdentity,
    TrainingConfig,
    WalkForwardConfig,
    WalkForwardFoldResult,
    WalkForwardFoldSpec,
    compute_chronological_split_sizes,
    compute_walk_forward_folds,
    evaluate_stock_lstm_model,
    load_stock_model_artifact,
    prepare_feature_dataframe,
    prepare_stock_dataset_from_dataframe,
    prepare_stock_dataset_with_explicit_splits,
    prepare_walk_forward_fold_dataset,
    run_walk_forward_backtest,
    summarize_walk_forward_folds,
    train_stock_lstm_model,
    update_stock_artifact_evaluation_metadata,
)
from backend.ml.walk_forward import _assert_fold_leakage_invariants, _pct_improvement


def _synthetic_ohlcv_df(
    num_days: int = 230,
    *,
    base_price: float = 1500.0,
    slope: float = 1.6,
    phase_shift: float = 0.0,
) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        oscillation = math.sin((idx + phase_shift) * 0.25) * 16.0
        close = base_price + idx * slope + oscillation
        open_p = close - 2.0
        high = max(open_p, close) + 6.0
        low = min(open_p, close) - 6.0
        volume = 700000 + (idx * 1000)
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


def test_compute_walk_forward_folds_exact_counts_and_validation() -> None:
    ds_cfg = MLDatasetConfig(sequence_length=90, target_type=TARGET_TYPE_PCT_RETURN)
    wf_cfg = WalkForwardConfig(n_windows=7, window_size=22, min_train_samples=150)

    folds = compute_walk_forward_folds(357, wf_config=wf_cfg, dataset_config=ds_cfg)
    assert len(folds) == 7
    assert folds[0].train_count == 168
    assert folds[0].validation_count == 35
    assert folds[0].test_count == 22
    assert folds[0].test_sample_start == 203
    assert folds[0].test_sample_end == 225

    assert folds[-1].train_count == 276
    assert folds[-1].validation_count == 59
    assert folds[-1].test_count == 22
    assert folds[-1].test_sample_end == 357

    for idx in range(len(folds) - 1):
        assert folds[idx].test_sample_end == folds[idx + 1].test_sample_start
        assert folds[idx].train_count < folds[idx + 1].train_count

    with pytest.raises(InsufficientHistoricalDataError):
        compute_walk_forward_folds(290, wf_config=wf_cfg, dataset_config=ds_cfg)

    with pytest.raises(InsufficientHistoricalDataError):
        compute_walk_forward_folds(100, wf_config=wf_cfg, dataset_config=ds_cfg)

    with pytest.raises(MLConfigurationError):
        WalkForwardConfig(n_windows=0)
    with pytest.raises(MLConfigurationError):
        WalkForwardConfig(window_size=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("target_type", [TARGET_TYPE_CLOSE, TARGET_TYPE_PCT_RETURN])
def test_explicit_splits_match_standard_preparation_exactly(target_type: str) -> None:
    df = _synthetic_ohlcv_df(190, base_price=1800.0, slope=2.0)
    cfg = MLDatasetConfig(sequence_length=25, target_type=target_type)
    std_ds = prepare_stock_dataset_from_dataframe(df, symbol="INFY", exchange="NSE", config=cfg)

    train_c, val_c, test_c = compute_chronological_split_sizes(std_ds.metadata.total_samples, cfg)
    exp_ds = prepare_stock_dataset_with_explicit_splits(
        df,
        symbol="INFY",
        exchange="NSE",
        config=cfg,
        train_count=train_c,
        validation_count=val_c,
        test_count=test_c,
    )

    assert np.allclose(exp_ds.train.X, std_ds.train.X, atol=1e-12)
    assert np.allclose(exp_ds.train.y, std_ds.train.y, atol=1e-12)
    assert np.allclose(exp_ds.validation.X, std_ds.validation.X, atol=1e-12)
    assert np.allclose(exp_ds.test.X, std_ds.test.X, atol=1e-12)
    assert exp_ds.test.target_dates == std_ds.test.target_dates
    assert np.allclose(exp_ds.feature_scaler.scale_, std_ds.feature_scaler.scale_, atol=1e-12)
    assert np.allclose(exp_ds.target_scaler.scale_, std_ds.target_scaler.scale_, atol=1e-12)


def test_fold_dataset_truncation_alignment_and_zero_leakage() -> None:
    df = _synthetic_ohlcv_df(210, base_price=2100.0, slope=1.5)
    ds_cfg = MLDatasetConfig(sequence_length=20, target_type=TARGET_TYPE_PCT_RETURN)
    wf_cfg = WalkForwardConfig(n_windows=3, window_size=10, min_train_samples=50)

    full_ds = prepare_stock_dataset_from_dataframe(df, symbol="SBIN", exchange="NSE", config=ds_cfg)
    full_target_dates = (
        full_ds.train.target_dates + full_ds.validation.target_dates + full_ds.test.target_dates
    )

    folds = compute_walk_forward_folds(
        full_ds.metadata.total_samples,
        wf_config=wf_cfg,
        dataset_config=ds_cfg,
    )
    fold1 = folds[0]
    fold_ds = prepare_walk_forward_fold_dataset(
        df,
        symbol="SBIN",
        exchange="NSE",
        dataset_config=ds_cfg,
        fold=fold1,
    )

    assert fold_ds.metadata.usable_end_date == fold_ds.test.target_dates[-1]
    assert fold_ds.test.target_dates == full_target_dates[fold1.test_sample_start : fold1.test_sample_end]
    assert fold_ds.train.target_dates[-1] < fold_ds.validation.target_dates[0]
    assert fold_ds.validation.target_dates[-1] < fold_ds.test.target_dates[0]

    # Perturb raw rows strictly after fold 1 cutoff -> fold dataset must be bit-identical
    df_after_perturbed = df.copy()
    cutoff = pd.Timestamp(fold_ds.metadata.usable_end_date)
    mask_after = df_after_perturbed["date"] > cutoff
    assert mask_after.any()
    df_after_perturbed.loc[mask_after, "close"] = df_after_perturbed.loc[mask_after, "close"] * 2.5
    df_after_perturbed.loc[mask_after, "high"] = df_after_perturbed.loc[mask_after, "close"] + 15.0

    fold_ds_after = prepare_walk_forward_fold_dataset(
        df_after_perturbed,
        symbol="SBIN",
        exchange="NSE",
        dataset_config=ds_cfg,
        fold=fold1,
    )
    assert np.allclose(fold_ds.test.X, fold_ds_after.test.X, atol=1e-12)
    assert np.allclose(fold_ds.test.y, fold_ds_after.test.y, atol=1e-12)
    assert np.allclose(fold_ds.target_scaler.scale_, fold_ds_after.target_scaler.scale_, atol=1e-12)

    # Perturb closes inside evaluation window -> scalers & train/val y must remain identical
    df_eval_perturbed = df.copy()
    eval_start = pd.Timestamp(fold_ds.test.target_dates[0])
    mask_eval = (df_eval_perturbed["date"] >= eval_start) & (df_eval_perturbed["date"] <= cutoff)
    df_eval_perturbed.loc[mask_eval, "close"] = df_eval_perturbed.loc[mask_eval, "close"] * 1.4
    df_eval_perturbed.loc[mask_eval, "high"] = df_eval_perturbed.loc[mask_eval, "close"] + 12.0

    fold_ds_eval = prepare_walk_forward_fold_dataset(
        df_eval_perturbed,
        symbol="SBIN",
        exchange="NSE",
        dataset_config=ds_cfg,
        fold=fold1,
    )
    assert np.allclose(fold_ds.feature_scaler.scale_, fold_ds_eval.feature_scaler.scale_, atol=1e-12)
    assert np.allclose(fold_ds.target_scaler.scale_, fold_ds_eval.target_scaler.scale_, atol=1e-12)
    assert np.allclose(fold_ds.train.y, fold_ds_eval.train.y, atol=1e-12)
    assert np.allclose(fold_ds.validation.y, fold_ds_eval.validation.y, atol=1e-12)


def test_run_walk_forward_backtest_artifacts_isolation_and_summary(tmp_path: Path) -> None:
    nse_df = _synthetic_ohlcv_df(160, base_price=2400.0, slope=1.5, phase_shift=0.0)
    bse_df = _synthetic_ohlcv_df(160, base_price=2415.0, slope=-1.2, phase_shift=1.5)

    ds_cfg = MLDatasetConfig(sequence_length=20, target_type=TARGET_TYPE_PCT_RETURN)
    wf_cfg = WalkForwardConfig(n_windows=2, window_size=8, min_train_samples=40)
    wf_root = tmp_path / "models_walk_forward"
    tr_cfg = TrainingConfig(
        epochs=2,
        batch_size=16,
        lstm_units_first=8,
        lstm_units_second=4,
        dropout_rate=0.1,
        early_stopping_patience=2,
        sequence_length=20,
        random_seed=42,
        shuffle_training_batches=False,
        artifact_root=wf_root,
        model_version="v1_pct_return_wf",
    )

    nse_res = run_walk_forward_backtest(
        nse_df,
        symbol="TCS",
        exchange="NSE",
        dataset_config=ds_cfg,
        training_config=tr_cfg,
        wf_config=wf_cfg,
        artifact_root=wf_root,
    )
    bse_res = run_walk_forward_backtest(
        bse_df,
        symbol="TCS",
        exchange="BSE",
        dataset_config=ds_cfg,
        training_config=tr_cfg,
        wf_config=wf_cfg,
        artifact_root=wf_root,
    )

    assert DEFAULT_WALK_FORWARD_ARTIFACT_ROOT == Path("artifacts/models_walk_forward")
    assert nse_res.identity.model_key == "NSE__TCS"
    assert bse_res.identity.model_key == "BSE__TCS"
    assert len(nse_res.folds) == 2
    assert nse_res.folds[0].artifact_dir == wf_root / "fold_01" / "NSE" / "TCS"
    assert bse_res.folds[0].artifact_dir == wf_root / "fold_01" / "BSE" / "TCS"

    for fold_res in nse_res.folds:
        assert fold_res.reload_max_abs_pred_diff <= 1e-7
        assert fold_res.beat_persistence_rmse == (fold_res.lstm_rmse_inr < fold_res.baseline_rmse_inr)
        loaded = load_stock_model_artifact(
            nse_res.identity,
            artifact_root=wf_root / f"fold_{fold_res.fold_index:02d}",
        )
        assert loaded.metadata["target_type"] == TARGET_TYPE_PCT_RETURN
        assert loaded.metadata["walk_forward"]["fold_index"] == fold_res.fold_index
        assert loaded.metadata["walk_forward"]["method"] == "expanding_window"
        assert loaded.metadata["test_dates"] == [r.target_date.isoformat() for r in fold_res.records]
        assert "evaluation_metrics" in loaded.metadata

    assert nse_res.summary["n_windows"] == 2
    assert nse_res.summary["wins_rmse"] == sum(1 for f in nse_res.folds if f.beat_persistence_rmse)
    assert nse_res.summary["pooled_sample_count"] == 16


def test_update_metadata_rejects_protected_extra_metadata_keys(tmp_path: Path) -> None:
    df = _synthetic_ohlcv_df(140, base_price=1500.0, slope=1.0)
    ds_cfg = MLDatasetConfig(sequence_length=20, target_type=TARGET_TYPE_PCT_RETURN)
    ds = prepare_stock_dataset_from_dataframe(df, symbol="RELIANCE", exchange="NSE", config=ds_cfg)

    exp_root = tmp_path / "wf_collision"
    tr_cfg = TrainingConfig(
        epochs=1,
        batch_size=16,
        lstm_units_first=8,
        lstm_units_second=4,
        dropout_rate=0.1,
        early_stopping_patience=1,
        sequence_length=20,
        artifact_root=exp_root,
    )
    res = train_stock_lstm_model(ds, config=tr_cfg)
    ev = evaluate_stock_lstm_model(res.model, ds)

    with pytest.raises(ArtifactPersistenceError, match="protected metadata"):
        update_stock_artifact_evaluation_metadata(
            ds.identity,
            ev,
            artifact_root=exp_root,
            extra_metadata={"model_sha256": "tampered"},
        )


def test_walk_forward_split_metadata_distinguishes_configured_and_realized_ratios(
    tmp_path: Path,
) -> None:
    df = _synthetic_ohlcv_df(160, base_price=2400.0, slope=1.5)
    ds_cfg = MLDatasetConfig(sequence_length=10, target_type=TARGET_TYPE_PCT_RETURN)
    wf_cfg = WalkForwardConfig(n_windows=3, window_size=8, min_train_samples=40)
    wf_root = tmp_path / "wf_split_meta"
    tr_cfg = TrainingConfig(
        epochs=1,
        batch_size=16,
        lstm_units_first=8,
        lstm_units_second=4,
        dropout_rate=0.1,
        early_stopping_patience=1,
        sequence_length=10,
        random_seed=42,
        shuffle_training_batches=False,
        artifact_root=wf_root,
    )

    wf_res = run_walk_forward_backtest(
        df,
        symbol="TCS",
        exchange="NSE",
        dataset_config=ds_cfg,
        training_config=tr_cfg,
        wf_config=wf_cfg,
        artifact_root=wf_root,
    )

    realized_test_ratios: list[float] = []
    for fold_res in wf_res.folds:
        loaded = load_stock_model_artifact(
            wf_res.identity,
            artifact_root=wf_root / f"fold_{fold_res.fold_index:02d}",
        )
        meta = loaded.metadata
        assert meta["configured_split_ratios"] == {
            "train": pytest.approx(0.70),
            "validation": pytest.approx(0.15),
            "test": pytest.approx(0.15),
        }

        total = fold_res.train_samples + fold_res.validation_samples + fold_res.test_samples
        expected_realized = {
            "train": fold_res.train_samples / total,
            "validation": fold_res.validation_samples / total,
            "test": fold_res.test_samples / total,
        }
        assert meta["realized_split_ratios"] == pytest.approx(expected_realized, rel=1e-12, abs=1e-12)
        assert sum(meta["realized_split_ratios"].values()) == pytest.approx(1.0, rel=1e-9, abs=1e-9)
        assert meta["split_ratios"] == pytest.approx(meta["realized_split_ratios"], rel=1e-12, abs=1e-12)
        assert meta["realized_split_ratios"]["test"] != pytest.approx(0.15)
        realized_test_ratios.append(meta["realized_split_ratios"]["test"])

    # Realized test share decreases across expanding folds
    assert realized_test_ratios[0] > realized_test_ratios[1] > realized_test_ratios[2]


def test_compute_walk_forward_folds_intermediate_threshold_and_zero_validation() -> None:
    ds_cfg = MLDatasetConfig(sequence_length=90, target_type=TARGET_TYPE_PCT_RETURN)
    wf_cfg = WalkForwardConfig(n_windows=7, window_size=22, min_train_samples=150)

    # Exact minimum viable sequence count for default config (T=335 passes, T=334 fails)
    min_folds = compute_walk_forward_folds(335, wf_config=wf_cfg, dataset_config=ds_cfg)
    assert len(min_folds) == 7
    assert min_folds[0].train_count == 150
    assert min_folds[0].validation_count == 31
    assert min_folds[0].test_count == 22
    assert min_folds[-1].test_sample_end == 335

    with pytest.raises(InsufficientHistoricalDataError):
        compute_walk_forward_folds(334, wf_config=wf_cfg, dataset_config=ds_cfg)

    # Explicitly verify all intermediate folds folds[1]..folds[5]
    folds = compute_walk_forward_folds(400, wf_config=wf_cfg, dataset_config=ds_cfg)
    for idx in range(len(folds)):
        f = folds[idx]
        assert f.fold_index == idx + 1
        assert f.test_count == 22
        assert f.train_count + f.validation_count == f.test_sample_start
        assert f.total_samples == f.test_sample_end
        if 1 <= idx <= 5:
            assert f.train_count > folds[idx - 1].train_count
            assert f.validation_count >= folds[idx - 1].validation_count
            assert folds[idx - 1].test_sample_end == f.test_sample_start
            assert f.test_sample_end == folds[idx + 1].test_sample_start

    # Trigger val_count < 1 guard independently of min_train_samples
    tiny_val_ds_cfg = MLDatasetConfig(
        sequence_length=10,
        train_ratio=0.90,
        validation_ratio=0.01,
        test_ratio=0.09,
        target_type=TARGET_TYPE_PCT_RETURN,
    )
    tiny_wf_cfg = WalkForwardConfig(n_windows=2, window_size=5, min_train_samples=10)
    with pytest.raises(InsufficientHistoricalDataError, match="validation=0"):
        compute_walk_forward_folds(60, wf_config=tiny_wf_cfg, dataset_config=tiny_val_ds_cfg)


def test_prepare_walk_forward_fold_dataset_error_branches() -> None:
    df = _synthetic_ohlcv_df(160, base_price=1900.0, slope=1.2)
    ds_cfg = MLDatasetConfig(sequence_length=20, target_type=TARGET_TYPE_PCT_RETURN)
    usable_full, _, _ = prepare_feature_dataframe(df, config=ds_cfg)

    oversized_fold = WalkForwardFoldSpec(
        fold_index=1,
        train_count=80,
        validation_count=20,
        test_count=10,
        test_sample_start=120,
        test_sample_end=len(usable_full) + 5,
    )
    with pytest.raises(MLDataPreparationError, match="cutoff index"):
        prepare_walk_forward_fold_dataset(
            df,
            symbol="INFY",
            exchange="NSE",
            dataset_config=ds_cfg,
            fold=oversized_fold,
            precomputed_usable=usable_full,
        )

    # Shifted warm-up start date detected when precomputed_usable disagrees with truncated warm-up start
    valid_fold = WalkForwardFoldSpec(
        fold_index=1,
        train_count=40,
        validation_count=10,
        test_count=8,
        test_sample_start=50,
        test_sample_end=58,
    )
    shifted_usable = usable_full.copy()
    shifted_usable.iloc[0, shifted_usable.columns.get_loc("date")] = (
        pd.Timestamp(shifted_usable["date"].iloc[0]) - pd.Timedelta(days=1)
    )
    with pytest.raises(MLDataPreparationError, match="warm-up start date shifted"):
        prepare_walk_forward_fold_dataset(
            df,
            symbol="INFY",
            exchange="NSE",
            dataset_config=ds_cfg,
            fold=valid_fold,
            precomputed_usable=shifted_usable,
        )


def test_assert_fold_leakage_invariants_rejects_every_violation() -> None:
    df = _synthetic_ohlcv_df(180, base_price=2000.0, slope=1.5)
    ds_cfg = MLDatasetConfig(sequence_length=20, target_type=TARGET_TYPE_PCT_RETURN)
    wf_cfg = WalkForwardConfig(n_windows=2, window_size=10, min_train_samples=50)
    full_ds = prepare_stock_dataset_from_dataframe(df, symbol="SBIN", exchange="NSE", config=ds_cfg)
    folds = compute_walk_forward_folds(
        full_ds.metadata.total_samples, wf_config=wf_cfg, dataset_config=ds_cfg
    )
    fold = folds[0]
    ds = prepare_walk_forward_fold_dataset(
        df, symbol="SBIN", exchange="NSE", dataset_config=ds_cfg, fold=fold
    )
    meta = ds.metadata

    # Valid baseline passes cleanly
    _assert_fold_leakage_invariants(ds, fold, prev_test_end_date=None)

    # New check 1: feature_scaler.n_samples_seen_ mismatch
    bad_feat_scaler = copy.deepcopy(ds.feature_scaler)
    bad_feat_scaler.n_samples_seen_ += 1
    with pytest.raises(MLDataPreparationError, match="feature_scaler fitted on"):
        _assert_fold_leakage_invariants(replace(ds, feature_scaler=bad_feat_scaler), fold, None)

    # New check 2: scaler_fit_target_end_date != train_target_end_date
    bad_scaler_end = replace(
        meta, scaler_fit_target_end_date=meta.train_target_end_date + timedelta(days=1)
    )
    with pytest.raises(MLDataPreparationError, match="scaler_fit_target_end_date"):
        _assert_fold_leakage_invariants(replace(ds, metadata=bad_scaler_end), fold, None)

    # New check 3a: feature_scaler identity mismatch
    other_id = StockIdentity.from_symbol("TCS", exchange="NSE")
    wrong_feat_id = copy.deepcopy(ds.feature_scaler)
    wrong_feat_id.identity = other_id
    with pytest.raises(MLDataPreparationError, match="scaler identities"):
        _assert_fold_leakage_invariants(replace(ds, feature_scaler=wrong_feat_id), fold, None)

    # New check 3b: target_scaler identity mismatch
    wrong_tgt_id = copy.deepcopy(ds.target_scaler)
    wrong_tgt_id.identity = other_id
    with pytest.raises(MLDataPreparationError, match="scaler identities"):
        _assert_fold_leakage_invariants(replace(ds, target_scaler=wrong_tgt_id), fold, None)

    # Existing checks: target_scaler sample count, split overlaps, feature scaler end, prev fold overlap
    bad_tgt_scaler = copy.deepcopy(ds.target_scaler)
    bad_tgt_scaler.n_samples_seen_ += 1
    with pytest.raises(MLDataPreparationError, match="target_scaler fitted on"):
        _assert_fold_leakage_invariants(replace(ds, target_scaler=bad_tgt_scaler), fold, None)

    bad_train_val = replace(meta, train_target_end_date=meta.validation_target_start_date)
    with pytest.raises(MLDataPreparationError, match="overlaps validation_target_start"):
        _assert_fold_leakage_invariants(replace(ds, metadata=bad_train_val), fold, None)

    bad_val_test = replace(meta, validation_target_end_date=meta.test_target_start_date)
    with pytest.raises(MLDataPreparationError, match="overlaps test_target_start"):
        _assert_fold_leakage_invariants(replace(ds, metadata=bad_val_test), fold, None)

    bad_feat_end = replace(meta, scaler_fit_feature_end_date=meta.validation_target_start_date)
    with pytest.raises(MLDataPreparationError, match="reaches validation period"):
        _assert_fold_leakage_invariants(replace(ds, metadata=bad_feat_end), fold, None)

    with pytest.raises(MLDataPreparationError, match="overlaps previous fold end"):
        _assert_fold_leakage_invariants(ds, fold, prev_test_end_date=meta.test_target_start_date)


def _make_stub_fold_result(
    fold_index: int,
    records: tuple[BacktestRecord, ...],
    *,
    rmse_imp: float = 10.0,
    mae_imp: float = 10.0,
    cum_ret: float = 0.02,
) -> WalkForwardFoldResult:
    d0 = records[0].origin_date
    d1 = records[-1].target_date
    return WalkForwardFoldResult(
        fold_index=fold_index,
        train_samples=50,
        validation_samples=10,
        test_samples=len(records),
        train_target_start=d0,
        train_target_end=d0,
        validation_target_start=d0,
        validation_target_end=d0,
        test_target_start=records[0].target_date,
        test_target_end=d1,
        scaler_fit_feature_end_date=d0,
        epochs_trained=1,
        best_epoch=1,
        best_val_loss=0.01,
        lstm_rmse_inr=9.0,
        baseline_rmse_inr=10.0,
        lstm_mae_inr=9.0,
        baseline_mae_inr=10.0,
        lstm_mape_percent=1.0,
        baseline_mape_percent=1.1,
        lstm_return_rmse=0.01,
        lstm_return_mae=0.01,
        baseline_return_rmse=0.012,
        baseline_return_mae=0.012,
        mean_predicted_return=0.001,
        mean_actual_return=0.001,
        window_cumulative_return=cum_ret,
        window_return_volatility=0.01,
        rmse_improvement_pct=rmse_imp,
        mae_improvement_pct=mae_imp,
        beat_persistence_rmse=rmse_imp > 0.0,
        beat_persistence_mae=mae_imp > 0.0,
        artifact_dir=Path("."),
        model_sha256="abc",
        reload_max_abs_pred_diff=0.0,
        records=records,
    )


def test_pct_improvement_and_summarize_walk_forward_folds_hardening() -> None:
    assert _pct_improvement(10.0, 8.0) == pytest.approx(20.0)
    assert _pct_improvement(10.0, 12.0) == pytest.approx(-20.0)

    for bad_base in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ModelEvaluationError):
            _pct_improvement(bad_base, 1.0)  # type: ignore[arg-type]

    with pytest.raises(ModelEvaluationError):
        _pct_improvement(10.0, False)  # type: ignore[arg-type]

    with pytest.raises(MLDataPreparationError):
        summarize_walk_forward_folds(())

    base_date = pd.Timestamp("2025-01-01").date()
    r1 = BacktestRecord(
        origin_date=base_date,
        target_date=base_date + timedelta(days=1),
        actual_close_inr=102.0,
        predicted_close_inr=101.0,
        baseline_close_inr=100.0,
        prediction_error_inr=-1.0,
        baseline_error_inr=-2.0,
    )
    r2 = BacktestRecord(
        origin_date=base_date + timedelta(days=1),
        target_date=base_date + timedelta(days=2),
        actual_close_inr=104.0,
        predicted_close_inr=103.5,
        baseline_close_inr=102.0,
        prediction_error_inr=-0.5,
        baseline_error_inr=-2.0,
    )

    valid_summary = summarize_walk_forward_folds(
        (
            _make_stub_fold_result(1, (r1,), rmse_imp=10.0, mae_imp=10.0, cum_ret=0.02),
            _make_stub_fold_result(2, (r2,), rmse_imp=-5.0, mae_imp=-5.0, cum_ret=-0.01),
        )
    )
    assert valid_summary["n_windows"] == 2
    assert valid_summary["pooled_sample_count"] == 2
    assert valid_summary["wins_rmse"] == 1
    assert valid_summary["pooled_rmse_improvement_pct"] > 0.0

    # Duplicate target_date across folds rejected
    dup_r = replace(r2, target_date=r1.target_date)
    with pytest.raises(MLDataPreparationError, match="Duplicate target_date"):
        summarize_walk_forward_folds(
            (
                _make_stub_fold_result(1, (r1,)),
                _make_stub_fold_result(2, (dup_r,)),
            )
        )

    # Zero or negative baseline_close_inr rejected before return calculation
    for bad_close in (0.0, -10.0, float("nan")):
        bad_rec = replace(r2, baseline_close_inr=bad_close)
        with pytest.raises(ModelEvaluationError, match="baseline_close_inr"):
            summarize_walk_forward_folds(
                (
                    _make_stub_fold_result(1, (r1,)),
                    _make_stub_fold_result(2, (bad_rec,)),
                )
            )


def test_walk_forward_realistic_sequence_length_90_integration(tmp_path: Path) -> None:
    df = _synthetic_ohlcv_df(540, base_price=2200.0, slope=1.0)
    ds_cfg = MLDatasetConfig(sequence_length=90, target_type=TARGET_TYPE_PCT_RETURN)
    usable_full, _, _ = prepare_feature_dataframe(df, config=ds_cfg)
    total_sequences = len(usable_full) - ds_cfg.sequence_length

    wf_cfg = WalkForwardConfig(n_windows=7, window_size=22, min_train_samples=150)
    folds = compute_walk_forward_folds(
        total_sequences, wf_config=wf_cfg, dataset_config=ds_cfg
    )
    assert len(folds) == 7

    prev_test_end = None
    for fold in folds:
        ds = prepare_walk_forward_fold_dataset(
            df,
            symbol="RELIANCE",
            exchange="NSE",
            dataset_config=ds_cfg,
            fold=fold,
            precomputed_usable=usable_full,
        )
        _assert_fold_leakage_invariants(ds, fold, prev_test_end)
        assert ds.train.X.shape[1:] == (90, 13)
        assert ds.test.sample_count == 22
        prev_test_end = ds.metadata.test_target_end_date

    # Verify single-epoch training with 90-day lookback and Phase 5.7 metadata/callbacks
    wf_single_root = tmp_path / "wf_seq90"
    res = train_stock_lstm_model(
        ds,
        config=TrainingConfig(
            epochs=1,
            batch_size=32,
            lstm_units_first=8,
            lstm_units_second=4,
            dropout_rate=0.2,
            early_stopping_patience=1,
            sequence_length=90,
            artifact_root=wf_single_root,
        ),
    )
    loaded = load_stock_model_artifact(ds.identity, artifact_root=wf_single_root)
    assert loaded.metadata["sequence_length"] == 90
    assert loaded.metadata["configured_split_ratios"] == {
        "train": pytest.approx(0.70),
        "validation": pytest.approx(0.15),
        "test": pytest.approx(0.15),
    }
    assert sum(loaded.metadata["realized_split_ratios"].values()) == pytest.approx(1.0)
    assert res.epochs_trained == 1
