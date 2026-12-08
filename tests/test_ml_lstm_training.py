"""Comprehensive offline tests for Phase 4.2 LSTM architecture, training & evaluation."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.ml import (
    ALTERNATIVE_SEQUENCE_LENGTH,
    DEFAULT_SEQUENCE_LENGTH,
    FEATURE_COLUMNS,
    ArtifactPersistenceError,
    DatasetSplit,
    LSTMModelConfig,
    MLConfigurationError,
    MLDatasetConfig,
    ModelEvaluationError,
    ModelTrainingError,
    StockIdentity,
    TrainingConfig,
    build_lstm_model,
    compute_mae,
    compute_rmse,
    compute_safe_mape,
    evaluate_stock_lstm_model,
    get_stock_artifact_dir,
    load_stock_model_artifact,
    prepare_stock_dataset_from_dataframe,
    train_stock_lstm_model,
)


def _synthetic_ohlcv_df(
    num_days: int = 190,
    *,
    base_price: float = 1500.0,
    slope: float = 2.5,
    phase_shift: float = 0.0,
) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        oscillation = math.sin((idx + phase_shift) * 0.22) * 14.0
        close = base_price + idx * slope + oscillation
        open_p = close - 2.5
        high = max(open_p, close) + 6.0
        low = min(open_p, close) - 6.0
        volume = 800000 + (idx * 1500)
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


def _small_training_config(
    artifact_root: Path,
    *,
    sequence_length: int = ALTERNATIVE_SEQUENCE_LENGTH,
    epochs: int = 3,
    early_stopping_patience: int = 2,
    random_seed: int = 42,
) -> TrainingConfig:
    return TrainingConfig(
        epochs=epochs,
        batch_size=16,
        learning_rate=0.01,
        lstm_units_first=8,
        lstm_units_second=4,
        dropout_rate=0.1,
        early_stopping_patience=early_stopping_patience,
        sequence_length=sequence_length,
        random_seed=random_seed,
        shuffle_training_batches=False,
        artifact_root=artifact_root,
        model_version="test-v1",
    )


def test_lstm_architecture_shapes_for_90_60_and_single_layer_configs() -> None:
    n_features = len(FEATURE_COLUMNS)
    assert n_features == 13

    for seq_len in (DEFAULT_SEQUENCE_LENGTH, ALTERNATIVE_SEQUENCE_LENGTH):
        model = build_lstm_model(seq_len, n_features)
        assert model.input_shape == (None, seq_len, 13)
        assert model.output_shape == (None, 1)
        sample_in = np.zeros((2, seq_len, 13), dtype=np.float32)
        sample_out = model.predict(sample_in, verbose=0)
        assert sample_out.shape == (2, 1)

    single_layer_model = build_lstm_model(
        60,
        13,
        config=LSTMModelConfig(lstm_units_first=16, lstm_units_second=None, dropout_rate=0.0),
    )
    layer_names = [layer.name for layer in single_layer_model.layers]
    assert "lstm_1" in layer_names
    assert "lstm_2" not in layer_names
    assert single_layer_model.output_shape == (None, 1)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"lstm_units_first": 0},
        {"lstm_units_second": 0},
        {"dropout_rate": 1.0},
        {"dropout_rate": -0.1},
        {"learning_rate": 0.0},
        {"epochs": 0},
        {"batch_size": 0},
        {"early_stopping_patience": 0},
        {"sequence_length": 0},
        {"random_seed": -1},
        {"model_version": "   "},
    ],
)
def test_invalid_lstm_and_training_configs_rejected(bad_kwargs: dict[str, Any]) -> None:
    if set(bad_kwargs).issubset({"lstm_units_first", "lstm_units_second", "dropout_rate", "learning_rate"}):
        with pytest.raises(MLConfigurationError):
            LSTMModelConfig(**bad_kwargs)
    with pytest.raises(MLConfigurationError):
        TrainingConfig(**bad_kwargs)


def test_training_early_stopping_best_weight_restoration_and_round_trip(
    tmp_path: Path,
) -> None:
    df = _synthetic_ohlcv_df(190, base_price=2400.0, slope=3.0)
    ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="RELIANCE",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=ALTERNATIVE_SEQUENCE_LENGTH),
    )

    # Snapshot Phase 4.1 scaler bounds to verify training never mutates/refits them
    orig_feat_min = ds.feature_scaler.data_min_.copy()
    orig_tgt_max = ds.target_scaler.data_max_.copy()

    cfg = _small_training_config(
        tmp_path,
        sequence_length=ALTERNATIVE_SEQUENCE_LENGTH,
        epochs=15,
        early_stopping_patience=1,
    )
    # High learning rate + adversarial validation flip encourages validation deterioration -> early stopping
    adv_ds = replace(
        ds,
        validation=replace(ds.validation, y=np.linspace(-10.0, 20.0, ds.validation.sample_count)),
    )
    early_cfg = replace(cfg, learning_rate=0.5)
    result = train_stock_lstm_model(adv_ds, config=early_cfg)

    assert result.identity == ds.identity
    assert result.sequence_length == ALTERNATIVE_SEQUENCE_LENGTH
    assert result.num_features == 13
    assert result.epochs_trained <= early_cfg.epochs
    assert 1 <= result.best_epoch <= result.epochs_trained
    assert result.best_val_loss == pytest.approx(min(result.training_history["val_loss"]))

    # Restored weights must match the best recorded validation loss
    eval_metrics = result.model.evaluate(adv_ds.validation.X, adv_ds.validation.y, verbose=0)
    assert float(eval_metrics[0]) == pytest.approx(result.best_val_loss, rel=1e-5, abs=1e-5)

    # Phase 4.1 scalers must remain unchanged
    np.testing.assert_allclose(ds.feature_scaler.data_min_, orig_feat_min)
    np.testing.assert_allclose(ds.target_scaler.data_max_, orig_tgt_max)

    # Saved artifact structure and load round-trip
    assert result.model_path.is_file()
    assert result.metadata_path.is_file()
    loaded = load_stock_model_artifact(ds.identity, artifact_root=tmp_path)
    assert loaded.identity == ds.identity
    assert loaded.metadata["model_key"] == "NSE__RELIANCE"
    assert loaded.metadata["sequence_length"] == ALTERNATIVE_SEQUENCE_LENGTH
    assert loaded.metadata["feature_columns"] == list(FEATURE_COLUMNS)

    pred_before = result.model.predict(ds.test.X, verbose=0)
    pred_after = loaded.model.predict(ds.test.X, verbose=0)
    np.testing.assert_allclose(pred_before, pred_after, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loaded.target_scaler.scale_, ds.target_scaler.scale_)


def test_per_stock_and_nse_bse_isolation(tmp_path: Path) -> None:
    cfg_data = MLDatasetConfig(sequence_length=ALTERNATIVE_SEQUENCE_LENGTH)
    ds_rel_nse = prepare_stock_dataset_from_dataframe(
        _synthetic_ohlcv_df(160, base_price=2500.0, slope=3.0),
        symbol="RELIANCE",
        exchange="NSE",
        config=cfg_data,
    )
    ds_tcs_nse = prepare_stock_dataset_from_dataframe(
        _synthetic_ohlcv_df(160, base_price=3900.0, slope=-2.0, phase_shift=1.2),
        symbol="TCS",
        exchange="NSE",
        config=cfg_data,
    )
    ds_rel_bse = prepare_stock_dataset_from_dataframe(
        _synthetic_ohlcv_df(160, base_price=2490.0, slope=2.8, phase_shift=0.6),
        symbol="RELIANCE",
        exchange="BSE",
        config=cfg_data,
    )

    train_cfg = _small_training_config(tmp_path, epochs=2, early_stopping_patience=2)
    res_rel_nse = train_stock_lstm_model(ds_rel_nse, config=train_cfg)
    res_tcs_nse = train_stock_lstm_model(ds_tcs_nse, config=train_cfg)
    res_rel_bse = train_stock_lstm_model(ds_rel_bse, config=train_cfg)

    dirs = {res_rel_nse.artifact_dir, res_tcs_nse.artifact_dir, res_rel_bse.artifact_dir}
    assert len(dirs) == 3
    assert res_rel_nse.artifact_dir == get_stock_artifact_dir(ds_rel_nse.identity, tmp_path)
    assert res_rel_bse.artifact_dir == get_stock_artifact_dir(ds_rel_bse.identity, tmp_path)
    assert res_tcs_nse.artifact_dir == get_stock_artifact_dir(ds_tcs_nse.identity, tmp_path)

    # Cross-stock tampering detection: mismatched metadata key fails loudly on load
    bse_meta_path = res_rel_bse.metadata_path
    tampered = json.loads(bse_meta_path.read_text(encoding="utf-8"))
    tampered["model_key"] = "NSE__RELIANCE"
    bse_meta_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ArtifactPersistenceError):
        load_stock_model_artifact(ds_rel_bse.identity, artifact_root=tmp_path)

    # Non-existent stock artifact fails cleanly
    with pytest.raises(ArtifactPersistenceError):
        load_stock_model_artifact(StockIdentity.from_symbol("INFY", exchange="NSE"), artifact_root=tmp_path)


def test_training_ignores_test_split_completely(tmp_path: Path) -> None:
    df = _synthetic_ohlcv_df(190, base_price=1800.0, slope=2.2)
    ds_clean = prepare_stock_dataset_from_dataframe(
        df,
        symbol="INFY",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=DEFAULT_SEQUENCE_LENGTH),
    )

    shocked_test = DatasetSplit(
        name="test",
        X=ds_clean.test.X * 50.0,
        y=ds_clean.test.y * 50.0,
        origin_dates=ds_clean.test.origin_dates,
        target_dates=ds_clean.test.target_dates,
    )
    ds_shocked_test = replace(ds_clean, test=shocked_test)

    dir_clean = tmp_path / "clean"
    dir_shock = tmp_path / "shock"
    res_clean = train_stock_lstm_model(
        ds_clean,
        config=_small_training_config(dir_clean, sequence_length=DEFAULT_SEQUENCE_LENGTH, epochs=3),
    )
    res_shock = train_stock_lstm_model(
        ds_shocked_test,
        config=_small_training_config(dir_shock, sequence_length=DEFAULT_SEQUENCE_LENGTH, epochs=3),
    )

    assert res_clean.best_val_loss == pytest.approx(res_shock.best_val_loss, rel=1e-12, abs=1e-12)
    assert res_clean.training_history == res_shock.training_history
    np.testing.assert_allclose(
        res_clean.model.predict(ds_clean.validation.X, verbose=0),
        res_shock.model.predict(ds_clean.validation.X, verbose=0),
        rtol=1e-7,
        atol=1e-7,
    )


def test_evaluation_inr_metrics_backtesting_and_persistence_baseline(tmp_path: Path) -> None:
    df = _synthetic_ohlcv_df(200, base_price=2000.0, slope=4.0)
    ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="SBIN",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=DEFAULT_SEQUENCE_LENGTH),
    )
    res = train_stock_lstm_model(
        ds,
        config=_small_training_config(tmp_path, sequence_length=DEFAULT_SEQUENCE_LENGTH, epochs=3),
    )

    eval_result = evaluate_stock_lstm_model(res.model, ds)
    assert eval_result.identity == ds.identity
    assert eval_result.sequence_length == DEFAULT_SEQUENCE_LENGTH
    assert eval_result.lstm_metrics.sample_count == ds.test.sample_count
    assert eval_result.baseline_metrics.sample_count == ds.test.sample_count
    assert eval_result.lstm_metrics.rmse_inr >= 0.0
    assert eval_result.lstm_metrics.mae_inr >= 0.0
    assert eval_result.lstm_metrics.mape_percent is not None

    # Verify chronological date alignment and exact baseline == origin_date actual close (INR)
    close_by_date = df.set_index(df["date"].dt.date)["close"].to_dict()
    records = eval_result.records
    assert len(records) == ds.test.sample_count
    for idx, rec in enumerate(records):
        assert rec.origin_date == ds.test.origin_dates[idx]
        assert rec.target_date == ds.test.target_dates[idx]
        assert rec.origin_date < rec.target_date
        if idx > 0:
            assert records[idx - 1].target_date < rec.target_date
        assert rec.actual_close_inr == pytest.approx(close_by_date[rec.target_date], rel=1e-10)
        assert rec.baseline_close_inr == pytest.approx(close_by_date[rec.origin_date], rel=1e-10)
        assert rec.prediction_error_inr == pytest.approx(rec.predicted_close_inr - rec.actual_close_inr)
        assert rec.baseline_error_inr == pytest.approx(rec.baseline_close_inr - rec.actual_close_inr)

    # Pure metric sanity + zero-actual safe MAPE
    actual = np.array([100.0, 200.0])
    pred = np.array([110.0, 180.0])
    assert compute_rmse(actual, pred) == pytest.approx(math.sqrt((10.0**2 + 20.0**2) / 2.0))
    assert compute_mae(actual, pred) == pytest.approx(15.0)
    assert compute_safe_mape(actual, pred) == pytest.approx(10.0)
    assert compute_safe_mape(np.array([0.0, 100.0]), np.array([1.0, 100.0])) is None


@pytest.mark.parametrize("metric_fn", [compute_rmse, compute_mae, compute_safe_mape])
@pytest.mark.parametrize(
    ("bad_actual", "bad_predicted"),
    [
        ([True, False], [1.0, 0.0]),
        ([1.0, 0.0], [True, False]),
        (np.array([True, False], dtype=np.bool_), np.array([1.0, 0.0])),
        (np.array([1.0, 0.0]), np.array([False, True], dtype=np.bool_)),
        (np.array([1.0, True], dtype=object), np.array([1.0, 2.0])),
        (np.array([1.0, 2.0]), np.array([False, 2.0], dtype=object)),
    ],
)
def test_evaluation_metrics_reject_boolean_arrays(
    metric_fn: Any,
    bad_actual: Any,
    bad_predicted: Any,
) -> None:
    with pytest.raises(ModelEvaluationError, match="boolean"):
        metric_fn(bad_actual, bad_predicted)


def test_evaluation_metrics_accept_valid_numeric_lists_and_arrays() -> None:
    assert compute_rmse([10, 20], [10.0, 22.0]) == pytest.approx(math.sqrt(2.0))
    assert compute_mae([10, 20], [10.0, 22.0]) == pytest.approx(1.0)
    assert compute_safe_mape([10, 20], [10.0, 22.0]) == pytest.approx(5.0)


def test_training_and_evaluation_reject_invalid_or_mismatched_datasets(tmp_path: Path) -> None:
    df = _synthetic_ohlcv_df(160, base_price=1500.0, slope=2.0)
    ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="WIPRO",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=ALTERNATIVE_SEQUENCE_LENGTH),
    )

    # Sequence length mismatch between prepared dataset (60) and TrainingConfig (90)
    with pytest.raises(ModelTrainingError):
        train_stock_lstm_model(ds, config=_small_training_config(tmp_path, sequence_length=90))

    # Empty train split rejected
    empty_train_ds = replace(
        ds,
        train=DatasetSplit(
            name="train",
            X=np.empty((0, 60, 13), dtype=np.float64),
            y=np.empty((0,), dtype=np.float64),
            origin_dates=(),
            target_dates=(),
        ),
    )
    with pytest.raises(ModelTrainingError):
        train_stock_lstm_model(
            empty_train_ds,
            config=_small_training_config(tmp_path, sequence_length=ALTERNATIVE_SEQUENCE_LENGTH),
        )

    # Non-finite test set rejected during evaluation
    bad_test_ds = replace(
        ds,
        test=replace(ds.test, y=np.array([float("nan")] * ds.test.sample_count)),
    )
    model = build_lstm_model(ALTERNATIVE_SEQUENCE_LENGTH, len(FEATURE_COLUMNS))
    with pytest.raises(ModelEvaluationError):
        evaluate_stock_lstm_model(model, bad_test_ds)


def test_artifact_persistence_rollback_on_failure_and_checksum_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.ml import save_stock_model_artifact

    df = _synthetic_ohlcv_df(160, base_price=1600.0, slope=2.5)
    ds = prepare_stock_dataset_from_dataframe(
        df,
        symbol="AXISBANK",
        exchange="NSE",
        config=MLDatasetConfig(sequence_length=ALTERNATIVE_SEQUENCE_LENGTH),
    )
    model_v1 = build_lstm_model(ALTERNATIVE_SEQUENCE_LENGTH, len(FEATURE_COLUMNS))
    model_v2 = build_lstm_model(
        ALTERNATIVE_SEQUENCE_LENGTH,
        len(FEATURE_COLUMNS),
        config=LSTMModelConfig(lstm_units_first=12, lstm_units_second=None),
    )

    # 1. Fresh save failure (non-serializable metadata) must leave zero partial files
    with pytest.raises(ArtifactPersistenceError):
        save_stock_model_artifact(
            identity=ds.identity,
            model=model_v1,
            feature_scaler=ds.feature_scaler,
            target_scaler=ds.target_scaler,
            metadata={"bad_value": object()},
            artifact_root=tmp_path,
        )
    art_dir = get_stock_artifact_dir(ds.identity, tmp_path)
    assert list(art_dir.iterdir()) == []

    # 2. Save valid v1 artifact, then simulate failure when committing v2 metadata
    _, model_path, metadata_path = save_stock_model_artifact(
        identity=ds.identity,
        model=model_v1,
        feature_scaler=ds.feature_scaler,
        target_scaler=ds.target_scaler,
        metadata={"model_version": "v1"},
        artifact_root=tmp_path,
    )
    orig_v1_sha = json.loads(metadata_path.read_text(encoding="utf-8"))["model_sha256"]

    real_replace = os.replace

    def _fail_on_metadata_replace(src: Path | str, dst: Path | str) -> None:
        if Path(dst) == metadata_path:
            raise OSError("Simulated disk error replacing metadata.json")
        real_replace(src, dst)

    monkeypatch.setattr("backend.ml.artifacts.os.replace", _fail_on_metadata_replace)
    with pytest.raises(ArtifactPersistenceError):
        save_stock_model_artifact(
            identity=ds.identity,
            model=model_v2,
            feature_scaler=ds.feature_scaler,
            target_scaler=ds.target_scaler,
            metadata={"model_version": "v2"},
            artifact_root=tmp_path,
        )
    monkeypatch.undo()

    # Existing v1 model & metadata must remain intact, loadable, and clean of leftover .tmp/.bak files
    assert sorted(p.name for p in art_dir.iterdir()) == ["metadata.json", "model.keras"]
    reloaded = load_stock_model_artifact(ds.identity, artifact_root=tmp_path)
    assert reloaded.metadata["model_version"] == "v1"
    assert reloaded.metadata["model_sha256"] == orig_v1_sha

    # 3. Corrupted or swapped model.keras bytes must be rejected by SHA-256 check
    model_path.write_bytes(b"corrupted-or-mismatched-model-bytes")
    with pytest.raises(ArtifactPersistenceError, match="checksum mismatch"):
        load_stock_model_artifact(ds.identity, artifact_root=tmp_path)
