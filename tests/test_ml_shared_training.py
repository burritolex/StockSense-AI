"""Comprehensive offline tests for Phase 6.3.2 shared multi-stock LSTM training engine."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.ml.config import DEFAULT_ARTIFACT_ROOT, DEFAULT_WALK_FORWARD_ARTIFACT_ROOT
from backend.ml.exceptions import (
    ArtifactPersistenceError,
    InsufficientHistoricalDataError,
    MLConfigurationError,
    ModelTrainingError,
)
from backend.ml.model import build_lstm_model
from backend.ml.shared_artifacts import (
    DEFAULT_SHARED_ARTIFACT_ROOT,
    load_shared_model_artifact,
    save_shared_model_artifact,
)
from backend.ml.shared_dataset import SharedDatasetConfig, prepare_shared_dataset
from backend.ml.shared_features import SCALE_INVARIANT_FEATURE_COLUMNS, SharedFeatureConfig, build_multi_stock_sequence_panel
from backend.ml.shared_trainer import (
    SharedExpandingWindowConfig,
    SharedTrainingConfig,
    compute_shared_expanding_folds,
    prepare_shared_fold_dataset,
    run_shared_expanding_window_training,
    train_shared_lstm_model,
)


def _synthetic_ohlcv(
    num_days: int = 160,
    *,
    base_price: float = 1200.0,
    slope: float = 1.6,
    phase_shift: float = 0.0,
    base_volume: float = 900_000.0,
) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=num_days, freq="B")
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(dates):
        close = base_price + idx * slope + math.sin((idx + phase_shift) * 0.25) * (base_price * 0.025)
        open_p = close * (1.0 + 0.004 * math.cos(idx * 0.35 + phase_shift))
        high = max(open_p, close) * 1.01
        low = min(open_p, close) * 0.99
        vol = int(round(base_volume * (1.0 + 0.3 * math.sin(idx * 0.28 + phase_shift))))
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


def _build_prepared_dataset(
    *,
    seq_len: int = 15,
    num_days: int = 140,
    weighting_strategy: str = "equal_issuer",
    final_unseen_issuers: tuple[str, ...] = ("SBIN",),
) -> tuple[object, object]:
    frames: list[tuple[str, str | None, pd.DataFrame]] = [
        ("RELIANCE", "NSE", _synthetic_ohlcv(num_days, base_price=1400.0, slope=1.5, phase_shift=0.0)),
        ("TCS", "NSE", _synthetic_ohlcv(num_days, base_price=3200.0, slope=-0.9, phase_shift=0.7)),
        ("TCS", "BSE", _synthetic_ohlcv(num_days, base_price=3197.0, slope=-0.9, phase_shift=0.7, base_volume=200_000.0)),
        ("INFY", "NSE", _synthetic_ohlcv(num_days, base_price=1600.0, slope=1.9, phase_shift=1.4)),
        ("SBIN", "NSE", _synthetic_ohlcv(num_days, base_price=800.0, slope=1.1, phase_shift=2.1)),
    ]
    panel = build_multi_stock_sequence_panel(
        frames,
        config=SharedFeatureConfig(sequence_length=seq_len),
        skip_insufficient=False,
    )
    ds = prepare_shared_dataset(
        panel,
        config=SharedDatasetConfig(
            scaler_method="robust",
            weighting_strategy=weighting_strategy,
            final_unseen_issuers=final_unseen_issuers,
        ),
    )
    return panel, ds


def _small_shared_cfg(
    artifact_root: Path,
    *,
    seq_len: int = 15,
    epochs: int = 2,
    patience: int = 2,
) -> SharedTrainingConfig:
    return SharedTrainingConfig(
        epochs=epochs,
        batch_size=16,
        learning_rate=0.005,
        lstm_units_first=8,
        lstm_units_second=4,
        dropout_rate=0.1,
        early_stopping_patience=patience,
        sequence_length=seq_len,
        random_seed=42,
        shuffle_training_batches=False,
        chronological_interleave=True,
        artifact_root=artifact_root,
        model_version="test-shared-v1",
    )


def test_shared_lstm_architecture_defaults_and_config_validation() -> None:
    default_cfg = SharedTrainingConfig()
    assert default_cfg.sequence_length == 90
    assert default_cfg.lstm_units_first == 64
    assert default_cfg.lstm_units_second == 32
    assert default_cfg.dropout_rate == 0.2
    assert default_cfg.learning_rate == 0.001
    assert default_cfg.batch_size == 32
    assert default_cfg.epochs == 50
    assert default_cfg.early_stopping_patience == 10
    assert default_cfg.artifact_root == DEFAULT_SHARED_ARTIFACT_ROOT

    model = build_lstm_model(
        default_cfg.sequence_length,
        len(SCALE_INVARIANT_FEATURE_COLUMNS),
        config=default_cfg.to_model_config(),
    )
    assert model.input_shape == (None, 90, 11)
    assert model.output_shape == (None, 1)

    for bad in (
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"dropout_rate": 1.0},
        {"sequence_length": True},
        {"chronological_interleave": "yes"},
        {"model_version": "  "},
    ):
        with pytest.raises(MLConfigurationError):
            SharedTrainingConfig(**bad)  # type: ignore[arg-type]


def test_sample_weight_propagation_equal_issuer_and_weighted_gradient_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _panel, ds_eq = _build_prepared_dataset(weighting_strategy="equal_issuer")

    # Verify equal_issuer weights match in prepared train split (TCS dual-listed == INFY single-listed)
    tcs_sum = sum(w for w, iss in zip(ds_eq.train.sample_weights, ds_eq.train.issuer_keys) if iss == "TCS")
    infy_sum = sum(w for w, iss in zip(ds_eq.train.sample_weights, ds_eq.train.issuer_keys) if iss == "INFY")
    assert tcs_sum == pytest.approx(infy_sum, rel=1e-12)

    captured: dict[str, np.ndarray] = {}
    import keras

    orig_fit = keras.Model.fit

    def spy_fit(self, x=None, y=None, *args, **kwargs):
        captured["sample_weight"] = np.asarray(kwargs["sample_weight"], dtype=np.float64)
        return orig_fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(keras.Model, "fit", spy_fit)
    res_eq = train_shared_lstm_model(
        ds_eq,
        run_id="run_eq",
        config=_small_shared_cfg(tmp_path, epochs=2),
    )
    monkeypatch.undo()

    assert "sample_weight" in captured
    assert captured["sample_weight"].shape == (ds_eq.train.sample_count,)
    assert np.sum(captured["sample_weight"]) == pytest.approx(ds_eq.train.sample_count)

    # Confirm altered sample weights genuinely change gradient updates / trained weights
    boosted_weights = ds_eq.train.sample_weights.copy()
    for idx, iss in enumerate(ds_eq.train.issuer_keys):
        if iss == "TCS":
            boosted_weights[idx] *= 5.0
    ds_boosted = replace(ds_eq, train=replace(ds_eq.train, sample_weights=boosted_weights))
    res_boosted = train_shared_lstm_model(
        ds_boosted,
        run_id="run_boosted",
        config=_small_shared_cfg(tmp_path, epochs=2),
    )
    preds_eq = res_eq.model.predict(ds_eq.validation.X, verbose=0)
    preds_boosted = res_boosted.model.predict(ds_eq.validation.X, verbose=0)
    assert not np.allclose(preds_eq, preds_boosted, atol=1e-6)


def test_training_ignores_test_and_unseen_data_early_stopping_and_determinism(
    tmp_path: Path,
) -> None:
    _panel, ds_clean = _build_prepared_dataset(seq_len=15, num_days=140, final_unseen_issuers=("SBIN",))

    # Shock test_known_issuers and unseen_final_test by 100x -> training must be identical
    ds_shocked = replace(
        ds_clean,
        test_known_issuers=replace(
            ds_clean.test_known_issuers,
            X=ds_clean.test_known_issuers.X * 100.0 + 50.0,
            y=ds_clean.test_known_issuers.y * 100.0,
        ),
        unseen_final_test=replace(
            ds_clean.unseen_final_test,
            X=ds_clean.unseen_final_test.X * 100.0 - 50.0,
            y=ds_clean.unseen_final_test.y * 100.0,
        ),
    )

    root_a = tmp_path / "run_a"
    root_b = tmp_path / "run_b"
    cfg_a = _small_shared_cfg(root_a, epochs=2, patience=2)
    cfg_b = _small_shared_cfg(root_b, epochs=2, patience=2)

    res_a = train_shared_lstm_model(ds_clean, run_id="same_run", config=cfg_a)
    res_b = train_shared_lstm_model(ds_shocked, run_id="same_run", config=cfg_b)

    assert res_a.training_history == pytest.approx(res_b.training_history, rel=1e-7, abs=1e-7)
    np.testing.assert_allclose(
        res_a.model.predict(ds_clean.validation.X, verbose=0),
        res_b.model.predict(ds_clean.validation.X, verbose=0),
        rtol=1e-6,
        atol=1e-6,
    )

    # Validation-only EarlyStopping best-weight restoration
    adv_val = replace(
        ds_clean.validation,
        y=np.linspace(-2.0, 2.0, ds_clean.validation.sample_count),
    )
    ds_adv = replace(ds_clean, validation=adv_val)
    es_cfg = replace(_small_shared_cfg(tmp_path / "es", epochs=8, patience=1), learning_rate=0.5)
    es_res = train_shared_lstm_model(ds_adv, run_id="es_run", config=es_cfg)
    assert es_res.best_val_loss == pytest.approx(min(es_res.training_history["val_loss"]))
    eval_val = es_res.model.evaluate(ds_adv.validation.X, ds_adv.validation.y, verbose=0)
    assert float(eval_val[0]) == pytest.approx(es_res.best_val_loss, rel=1e-5, abs=1e-5)


def test_expanding_window_folds_fit_fresh_scalers_without_leakage(tmp_path: Path) -> None:
    panel, _ = _build_prepared_dataset(seq_len=15, num_days=165, final_unseen_issuers=("SBIN",))
    ds_cfg = SharedDatasetConfig(scaler_method="robust", final_unseen_issuers=("SBIN",))
    wf_cfg = SharedExpandingWindowConfig(n_folds=2, validation_dates=15, test_dates=15, min_train_dates=50)
    tr_cfg = _small_shared_cfg(tmp_path / "wf_shared", seq_len=15, epochs=1)

    wf_res = run_shared_expanding_window_training(
        panel,
        run_id="exp_wf",
        dataset_config=ds_cfg,
        training_config=tr_cfg,
        wf_config=wf_cfg,
    )
    assert len(wf_res.folds) == 2
    assert len(wf_res.results) == 2
    assert wf_res.folds[0].train_date_count < wf_res.folds[1].train_date_count
    assert wf_res.folds[0].test_end_date < wf_res.folds[1].test_start_date

    art_1 = load_shared_model_artifact("exp_wf", fold_id="fold_01", artifact_root=tr_cfg.artifact_root)
    art_2 = load_shared_model_artifact("exp_wf", fold_id="fold_02", artifact_root=tr_cfg.artifact_root)
    assert art_1.feature_scaler.n_sequences_seen_ < art_2.feature_scaler.n_sequences_seen_
    assert not np.allclose(art_1.feature_scaler.center_, art_2.feature_scaler.center_)

    # Perturbing dates strictly after fold_01 train_end_date must NOT affect fold_01 scaler
    mutated_X = panel.X.copy()
    cutoff_1 = wf_res.folds[0].train_end_date
    for i, d in enumerate(panel.target_dates):
        if d > cutoff_1:
            mutated_X[i] = mutated_X[i] * 20.0 + 100.0
    mutated_panel = replace(panel, X=mutated_X)
    fold_1_clean = prepare_shared_fold_dataset(panel, fold=wf_res.folds[0], config=ds_cfg)
    fold_1_mut = prepare_shared_fold_dataset(mutated_panel, fold=wf_res.folds[0], config=ds_cfg)
    np.testing.assert_array_equal(fold_1_clean.feature_scaler.center_, fold_1_mut.feature_scaler.center_)
    np.testing.assert_array_equal(fold_1_clean.feature_scaler.scale_, fold_1_mut.feature_scaler.scale_)

    # Insufficient chronological history raises InsufficientHistoricalDataError
    with pytest.raises(InsufficientHistoricalDataError):
        compute_shared_expanding_folds(
            panel,
            dataset_config=ds_cfg,
            wf_config=SharedExpandingWindowConfig(n_folds=5, validation_dates=30, test_dates=30, min_train_dates=80),
        )


def test_validation_rejects_bad_shapes_columns_weights_and_leakage(tmp_path: Path) -> None:
    _panel, ds = _build_prepared_dataset(seq_len=15, num_days=140, final_unseen_issuers=("SBIN",))
    cfg = _small_shared_cfg(tmp_path, seq_len=15, epochs=1)

    with pytest.raises(ModelTrainingError, match="sequence_length"):
        train_shared_lstm_model(ds, run_id="bad_seq", config=_small_shared_cfg(tmp_path, seq_len=90, epochs=1))

    with pytest.raises(ModelTrainingError, match="feature ordering"):
        bad_cols = (ds.metadata.feature_columns[1], ds.metadata.feature_columns[0], *ds.metadata.feature_columns[2:])
        bad_meta = replace(ds.metadata, feature_columns=bad_cols)
        train_shared_lstm_model(replace(ds, metadata=bad_meta), run_id="bad_cols", config=cfg)

    for bad_w in (
        np.zeros(ds.train.sample_count),
        -np.ones(ds.train.sample_count),
        np.full(ds.train.sample_count, float("nan")),
        np.array([True] * ds.train.sample_count),
    ):
        bad_train = replace(ds.train, sample_weights=bad_w)
        with pytest.raises(ModelTrainingError, match="sample_weights"):
            train_shared_lstm_model(replace(ds, train=bad_train), run_id="bad_w", config=cfg)

    bad_X = ds.train.X.copy()
    bad_X[0, 0, 0] = float("inf")
    with pytest.raises(ModelTrainingError, match="NaN or infinite"):
        train_shared_lstm_model(replace(ds, train=replace(ds.train, X=bad_X)), run_id="bad_x", config=cfg)

    empty_val = replace(ds.validation, X=np.empty((0, 15, 11)), y=np.empty((0,)))
    with pytest.raises(ModelTrainingError, match="empty"):
        train_shared_lstm_model(replace(ds, validation=empty_val), run_id="empty_val", config=cfg)


def test_shared_artifact_metadata_integrity_collision_and_per_stock_isolation(tmp_path: Path) -> None:
    _panel, ds = _build_prepared_dataset(seq_len=15, num_days=140, final_unseen_issuers=("SBIN",))
    art_root = tmp_path / "models_shared"
    res = train_shared_lstm_model(
        ds,
        run_id="shared_art_test",
        fold_id="fold_01",
        config=_small_shared_cfg(art_root, seq_len=15, epochs=1),
    )

    loaded = load_shared_model_artifact("shared_art_test", fold_id="fold_01", artifact_root=art_root)
    meta = loaded.metadata
    required_keys = {
        "artifact_type",
        "run_id",
        "fold_id",
        "model_version",
        "architecture",
        "sequence_length",
        "num_features",
        "feature_columns",
        "target_type",
        "target_formula",
        "reconstruction_formula",
        "model_config",
        "optimizer",
        "loss",
        "training_config",
        "weighting_strategy",
        "train_sample_count",
        "validation_sample_count",
        "train_date_range",
        "validation_date_range",
        "train_issuers",
        "final_unseen_issuers",
        "feature_scaler",
        "scaler_fit_sample_count",
        "epochs_trained",
        "best_epoch",
        "training_history",
        "model_sha256",
        "software_versions",
    }
    assert required_keys.issubset(meta.keys())
    # Must NOT store test metrics as training-selection criteria
    assert "test_metrics" not in meta
    assert "evaluation_metrics" not in meta

    # Collision protection refuses silent overwrite
    with pytest.raises(ArtifactPersistenceError, match="already exists"):
        train_shared_lstm_model(
            ds,
            run_id="shared_art_test",
            fold_id="fold_01",
            config=_small_shared_cfg(art_root, seq_len=15, epochs=1),
        )

    # Reject writing into protected per-stock directories
    for protected in (DEFAULT_ARTIFACT_ROOT, DEFAULT_WALK_FORWARD_ARTIFACT_ROOT):
        with pytest.raises(ArtifactPersistenceError, match="protected per-stock"):
            save_shared_model_artifact(
                run_id="illegal",
                model=res.model,
                feature_scaler=ds.feature_scaler,
                metadata={"feature_columns": list(SCALE_INVARIANT_FEATURE_COLUMNS)},
                artifact_root=protected,
            )

    # SHA-256 verification detects corrupted .keras weights
    res.model_path.write_bytes(b"corrupted-weights")
    with pytest.raises(ArtifactPersistenceError, match="checksum mismatch"):
        load_shared_model_artifact("shared_art_test", fold_id="fold_01", artifact_root=art_root)
