"""Isolated training orchestration and expanding-window support for shared multi-stock LSTMs (Phase 6.3.2)."""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass
from datetime import date as DateType
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.ml.config import (
    DEFAULT_SEQUENCE_LENGTH,
    TARGET_FORMULAS,
    TARGET_RECONSTRUCTION_FORMULAS,
    TARGET_TYPE_PCT_RETURN,
    LSTMModelConfig,
)
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
    ModelTrainingError,
)
from backend.ml.model import build_lstm_model, set_reproducible_seeds
from backend.ml.shared_artifacts import DEFAULT_SHARED_ARTIFACT_ROOT, save_shared_model_artifact
from backend.ml.shared_dataset import (
    PreparedSharedDataset,
    SharedDatasetConfig,
    SharedDatasetMetadata,
    SharedFeatureScaler,
    _slice_split,
    _validate_panel_for_shared_dataset,
    resolve_issuer_keys,
)
from backend.ml.shared_features import SCALE_INVARIANT_FEATURE_COLUMNS, MultiStockSequencePanel


def _validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise MLConfigurationError(f"{name} must be an integer >= {minimum}.")
    return value


@dataclass(frozen=True)
class SharedTrainingConfig:
    """Hyperparameters and orchestration settings for the shared multi-stock LSTM."""

    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    lstm_units_first: int = 64
    lstm_units_second: int | None = 32
    dropout_rate: float = 0.2
    early_stopping_patience: int = 10
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    random_seed: int = 42
    shuffle_training_batches: bool = False
    chronological_interleave: bool = True
    artifact_root: Path = DEFAULT_SHARED_ARTIFACT_ROOT
    model_version: str = "shared_v1_pct_return"

    def __post_init__(self) -> None:
        _validate_positive_int(self.epochs, "epochs")
        _validate_positive_int(self.batch_size, "batch_size")
        _validate_positive_int(self.early_stopping_patience, "early_stopping_patience")
        _validate_positive_int(self.sequence_length, "sequence_length")
        _validate_positive_int(self.random_seed, "random_seed", minimum=0)
        if not isinstance(self.shuffle_training_batches, bool):
            raise MLConfigurationError("shuffle_training_batches must be a boolean.")
        if not isinstance(self.chronological_interleave, bool):
            raise MLConfigurationError("chronological_interleave must be a boolean.")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise MLConfigurationError("model_version must be a non-empty string.")
        if isinstance(self.artifact_root, str):
            object.__setattr__(self, "artifact_root", Path(self.artifact_root))
        elif not isinstance(self.artifact_root, Path):
            raise MLConfigurationError("artifact_root must be a Path or path string.")
        self.to_model_config()

    def to_model_config(self) -> LSTMModelConfig:
        return LSTMModelConfig(
            lstm_units_first=self.lstm_units_first,
            lstm_units_second=self.lstm_units_second,
            dropout_rate=self.dropout_rate,
            learning_rate=self.learning_rate,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": float(self.learning_rate),
            "lstm_units_first": self.lstm_units_first,
            "lstm_units_second": self.lstm_units_second,
            "dropout_rate": float(self.dropout_rate),
            "early_stopping_patience": self.early_stopping_patience,
            "sequence_length": self.sequence_length,
            "random_seed": self.random_seed,
            "shuffle_training_batches": self.shuffle_training_batches,
            "chronological_interleave": self.chronological_interleave,
            "model_version": self.model_version,
        }


@dataclass(frozen=True)
class SharedTrainingResult:
    """Structured outcome from training one shared multi-stock LSTM."""

    run_id: str
    fold_id: str | None
    model_version: str
    trained_at_utc: str
    sequence_length: int
    num_features: int
    feature_columns: tuple[str, ...]
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    training_history: dict[str, list[float]]
    runtime_seconds: float
    artifact_dir: Path
    model_path: Path
    metadata_path: Path
    model_sha256: str
    model: Any


@dataclass(frozen=True)
class SharedExpandingWindowConfig:
    """Configuration for chronological calendar-date expanding folds across known issuers."""

    n_folds: int = 3
    validation_dates: int = 22
    test_dates: int = 22
    min_train_dates: int = 120

    def __post_init__(self) -> None:
        _validate_positive_int(self.n_folds, "n_folds")
        _validate_positive_int(self.validation_dates, "validation_dates")
        _validate_positive_int(self.test_dates, "test_dates")
        _validate_positive_int(self.min_train_dates, "min_train_dates")


@dataclass(frozen=True)
class SharedExpandingFoldSpec:
    """Exact global target-date boundaries for one expanding shared LSTM fold."""

    fold_index: int
    fold_id: str
    train_date_count: int
    validation_date_count: int
    test_date_count: int
    train_end_date: DateType
    validation_start_date: DateType
    validation_end_date: DateType
    test_start_date: DateType
    test_end_date: DateType


@dataclass(frozen=True)
class SharedExpandingTrainingResult:
    """Collection of per-fold shared LSTM training runs with isolated fold scalers."""

    run_id: str
    folds: tuple[SharedExpandingFoldSpec, ...]
    results: tuple[SharedTrainingResult, ...]
    total_runtime_seconds: float


def _collect_software_versions(tf_module: Any, keras_module: Any) -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "python_implementation": sys.implementation.name,
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "tensorflow": str(getattr(tf_module, "__version__", "unknown")),
        "keras": str(getattr(keras_module, "__version__", "unknown")),
    }


def _validate_shared_dataset_for_training(
    dataset: PreparedSharedDataset,
    config: SharedTrainingConfig,
) -> tuple[int, int]:
    if not isinstance(dataset, PreparedSharedDataset):
        raise ModelTrainingError("dataset must be a PreparedSharedDataset instance.")

    seq_len = dataset.metadata.sequence_length
    if seq_len != config.sequence_length:
        raise ModelTrainingError(
            f"PreparedSharedDataset sequence_length ({seq_len}) does not match "
            f"SharedTrainingConfig.sequence_length ({config.sequence_length})."
        )

    expected_cols = SCALE_INVARIANT_FEATURE_COLUMNS
    if dataset.metadata.feature_columns != expected_cols:
        raise ModelTrainingError(
            f"Shared model requires feature ordering {expected_cols}, "
            f"got {dataset.metadata.feature_columns}."
        )
    if not dataset.feature_scaler.is_fitted:
        raise ModelTrainingError("Shared dataset feature_scaler must be fitted on training data.")
    if dataset.feature_scaler.feature_names != dataset.metadata.feature_columns:
        raise ModelTrainingError(
            "Dataset feature_scaler.feature_names does not match dataset.metadata.feature_columns."
        )

    num_features = len(dataset.metadata.feature_columns)
    for split_name, split in (("train", dataset.train), ("validation", dataset.validation)):
        if split.sample_count < 1:
            raise ModelTrainingError(f"Prepared shared '{split_name}' split cannot be empty.")
        if split.X.ndim != 3 or split.X.shape[1:] != (seq_len, num_features):
            raise ModelTrainingError(
                f"Prepared '{split_name}' X shape {split.X.shape} does not match expected "
                f"(N, {seq_len}, {num_features})."
            )
        if split.y.ndim != 1 or split.y.shape[0] != split.X.shape[0]:
            raise ModelTrainingError(
                f"Prepared '{split_name}' y shape {split.y.shape} does not align with X ({split.X.shape[0]})."
            )
        if not np.isfinite(split.X).all() or not np.isfinite(split.y).all():
            raise ModelTrainingError(f"Prepared '{split_name}' contains NaN or infinite values.")

        weights_raw = np.asarray(split.sample_weights)
        if weights_raw.dtype == np.bool_ or (
            weights_raw.dtype == object
            and any(isinstance(v, (bool, np.bool_)) for v in weights_raw.flat)
        ):
            raise ModelTrainingError(f"Prepared '{split_name}' sample_weights cannot contain booleans.")
        if (
            weights_raw.ndim != 1
            or weights_raw.shape[0] != split.sample_count
            or not np.isfinite(weights_raw).all()
            or np.any(weights_raw <= 0.0)
        ):
            raise ModelTrainingError(
                f"Prepared '{split_name}' sample_weights must be 1D, finite, strictly positive, "
                "and match sample_count."
            )

        if (
            len(split.origin_dates) != split.sample_count
            or len(split.target_dates) != split.sample_count
            or len(split.stock_keys) != split.sample_count
            or len(split.issuer_keys) != split.sample_count
        ):
            raise ModelTrainingError(
                f"Prepared '{split_name}' metadata tuple lengths do not match sample_count."
            )

    if not (max(dataset.train.target_dates) < min(dataset.validation.target_dates)):
        raise ModelTrainingError(
            "Chronological leakage detected: train target_dates reach validation target_dates."
        )

    held_out_issuers = set(dataset.metadata.tuning_unseen_issuers) | set(
        dataset.metadata.final_unseen_issuers
    )
    if not set(dataset.train.issuer_keys).isdisjoint(held_out_issuers):
        raise ModelTrainingError("Issuer leakage detected: held-out unseen issuer present in train.")
    if not set(dataset.validation.issuer_keys).isdisjoint(held_out_issuers):
        raise ModelTrainingError(
            "Issuer leakage detected: held-out unseen issuer present in validation."
        )

    return seq_len, num_features


def train_shared_lstm_model(
    dataset: PreparedSharedDataset,
    *,
    run_id: str,
    fold_id: str | None = None,
    config: SharedTrainingConfig | None = None,
) -> SharedTrainingResult:
    """Train one shared multi-stock LSTM strictly on train/validation splits with sample weights.

    Never accesses test splits or unseen-issuer splits, and never saves test metrics into metadata.
    """
    cfg = config if config is not None else SharedTrainingConfig()
    seq_len, num_features = _validate_shared_dataset_for_training(dataset, cfg)

    if cfg.chronological_interleave:
        order = sorted(
            range(dataset.train.sample_count),
            key=lambda i: (dataset.train.target_dates[i], dataset.train.stock_keys[i]),
        )
        idx_arr = np.asarray(order, dtype=np.intp)
        train_X = np.ascontiguousarray(dataset.train.X[idx_arr], dtype=np.float32)
        train_y = np.ascontiguousarray(dataset.train.y[idx_arr], dtype=np.float32)
        train_weights = np.ascontiguousarray(dataset.train.sample_weights[idx_arr], dtype=np.float64)
    else:
        train_X = np.ascontiguousarray(dataset.train.X, dtype=np.float32)
        train_y = np.ascontiguousarray(dataset.train.y, dtype=np.float32)
        train_weights = np.ascontiguousarray(dataset.train.sample_weights, dtype=np.float64)

    val_X = np.ascontiguousarray(dataset.validation.X, dtype=np.float32)
    val_y = np.ascontiguousarray(dataset.validation.y, dtype=np.float32)

    import keras
    import tensorflow as tf
    from keras import callbacks

    set_reproducible_seeds(cfg.random_seed)
    model = build_lstm_model(
        sequence_length=seq_len,
        num_features=num_features,
        config=cfg.to_model_config(),
    )

    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=cfg.early_stopping_patience,
        restore_best_weights=True,
        mode="min",
    )

    t0 = time.perf_counter()
    fit_history = model.fit(
        train_X,
        train_y,
        sample_weight=train_weights,
        validation_data=(val_X, val_y),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle_training_batches,
        callbacks=[early_stopping],
        verbose=0,
    )
    runtime_seconds = float(time.perf_counter() - t0)

    training_history: dict[str, list[float]] = {
        key: [float(v) for v in values] for key, values in fit_history.history.items()
    }
    val_losses = training_history.get("val_loss", [])
    train_losses = training_history.get("loss", [])
    if not val_losses or not train_losses:
        raise ModelTrainingError("Shared LSTM training did not record loss/val_loss history.")
    if not np.isfinite(val_losses).all() or not np.isfinite(train_losses).all():
        raise ModelTrainingError("Shared LSTM training produced non-finite loss values.")

    best_idx = int(np.argmin(val_losses))
    best_epoch = best_idx + 1
    best_val_loss = float(val_losses[best_idx])
    final_train_loss = float(train_losses[-1])
    epochs_trained = len(val_losses)
    trained_at_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    # Deliberately record only train/validation metadata; never store test metrics here.
    metadata_payload: dict[str, Any] = {
        "model_version": cfg.model_version,
        "trained_at_utc": trained_at_utc,
        "architecture": "LSTM",
        "sequence_length": seq_len,
        "num_features": num_features,
        "feature_columns": list(dataset.metadata.feature_columns),
        "target_type": TARGET_TYPE_PCT_RETURN,
        "target_formula": TARGET_FORMULAS[TARGET_TYPE_PCT_RETURN],
        "reconstruction_formula": TARGET_RECONSTRUCTION_FORMULAS[TARGET_TYPE_PCT_RETURN],
        "model_config": cfg.to_model_config().to_dict(),
        "optimizer": "Adam",
        "loss": "mse",
        "training_config": cfg.to_dict(),
        "weighting_strategy": dataset.metadata.weighting_strategy,
        "train_sample_count": dataset.train.sample_count,
        "validation_sample_count": dataset.validation.sample_count,
        "train_counts_per_stock": dict(dataset.train.counts_per_stock),
        "train_counts_per_issuer": dict(dataset.train.counts_per_issuer),
        "validation_counts_per_stock": dict(dataset.validation.counts_per_stock),
        "validation_counts_per_issuer": dict(dataset.validation.counts_per_issuer),
        "train_date_range": {
            "start": dataset.metadata.train_target_start_date.isoformat(),
            "end": dataset.metadata.train_target_end_date.isoformat(),
        },
        "validation_date_range": {
            "start": dataset.metadata.validation_target_start_date.isoformat(),
            "end": dataset.metadata.validation_target_end_date.isoformat(),
        },
        "train_issuers": list(dataset.metadata.train_issuers),
        "tuning_unseen_issuers": list(dataset.metadata.tuning_unseen_issuers),
        "final_unseen_issuers": list(dataset.metadata.final_unseen_issuers),
        "scaler_fit_sample_count": dataset.metadata.scaler_fit_sample_count,
        "scaler_fit_observation_count": dataset.metadata.scaler_fit_observation_count,
        "scaler_fit_max_target_date": dataset.metadata.scaler_fit_max_target_date.isoformat(),
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": final_train_loss,
        "training_history": training_history,
        "runtime_seconds": runtime_seconds,
        "software_versions": _collect_software_versions(tf, keras),
    }

    artifact_dir, model_path, metadata_path, model_sha256 = save_shared_model_artifact(
        run_id=run_id,
        fold_id=fold_id,
        model=model,
        feature_scaler=dataset.feature_scaler,
        metadata=metadata_payload,
        artifact_root=cfg.artifact_root,
    )

    return SharedTrainingResult(
        run_id=run_id,
        fold_id=fold_id,
        model_version=cfg.model_version,
        trained_at_utc=trained_at_utc,
        sequence_length=seq_len,
        num_features=num_features,
        feature_columns=dataset.metadata.feature_columns,
        epochs_trained=epochs_trained,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        training_history=training_history,
        runtime_seconds=runtime_seconds,
        artifact_dir=artifact_dir,
        model_path=model_path,
        metadata_path=metadata_path,
        model_sha256=model_sha256,
        model=model,
    )


def compute_shared_expanding_folds(
    panel: MultiStockSequencePanel,
    *,
    dataset_config: SharedDatasetConfig | None = None,
    wf_config: SharedExpandingWindowConfig | None = None,
) -> tuple[SharedExpandingFoldSpec, ...]:
    """Compute expanding global target-date folds across known training issuers."""
    ds_cfg = dataset_config or SharedDatasetConfig()
    wf_cfg = wf_config or SharedExpandingWindowConfig()
    _validate_panel_for_shared_dataset(panel)
    issuer_keys, _, _ = resolve_issuer_keys(
        panel, allow_unknown_issuers=ds_cfg.allow_unknown_issuers
    )

    held_out = set(ds_cfg.tuning_unseen_issuers) | set(ds_cfg.final_unseen_issuers)
    missing_unseen = sorted(held_out - set(issuer_keys))
    if missing_unseen:
        raise MLDataValidationError(
            f"Requested unseen issuer(s) not present in panel: {', '.join(missing_unseen)}."
        )

    train_issuers = set(issuer_keys) - held_out
    if not train_issuers:
        raise InsufficientHistoricalDataError(
            "No known training issuers remain after excluding unseen issuer groups."
        )

    known_dates = sorted(
        {d for d, iss in zip(panel.target_dates, issuer_keys) if iss in train_issuers}
    )
    total_dates = len(known_dates)
    min_required = wf_cfg.min_train_dates + wf_cfg.validation_dates + wf_cfg.n_folds * wf_cfg.test_dates
    if total_dates < min_required:
        raise InsufficientHistoricalDataError(
            f"Insufficient global target dates ({total_dates}) across known issuers for "
            f"{wf_cfg.n_folds} expanding folds (min_train={wf_cfg.min_train_dates}, "
            f"val={wf_cfg.validation_dates}, test={wf_cfg.test_dates}; need >= {min_required})."
        )

    folds: list[SharedExpandingFoldSpec] = []
    for k in range(1, wf_cfg.n_folds + 1):
        test_end_idx = total_dates - (wf_cfg.n_folds - k) * wf_cfg.test_dates
        test_start_idx = test_end_idx - wf_cfg.test_dates
        val_end_idx = test_start_idx
        val_start_idx = val_end_idx - wf_cfg.validation_dates
        train_end_idx = val_start_idx

        if train_end_idx < wf_cfg.min_train_dates:
            raise InsufficientHistoricalDataError(
                f"Fold {k} has only {train_end_idx} training dates (< min_train_dates={wf_cfg.min_train_dates})."
            )

        folds.append(
            SharedExpandingFoldSpec(
                fold_index=k,
                fold_id=f"fold_{k:02d}",
                train_date_count=train_end_idx,
                validation_date_count=wf_cfg.validation_dates,
                test_date_count=wf_cfg.test_dates,
                train_end_date=known_dates[train_end_idx - 1],
                validation_start_date=known_dates[val_start_idx],
                validation_end_date=known_dates[val_end_idx - 1],
                test_start_date=known_dates[test_start_idx],
                test_end_date=known_dates[test_end_idx - 1],
            )
        )

    return tuple(folds)


def prepare_shared_fold_dataset(
    panel: MultiStockSequencePanel,
    *,
    fold: SharedExpandingFoldSpec,
    config: SharedDatasetConfig | None = None,
) -> PreparedSharedDataset:
    """Construct a fold-isolated dataset with a fresh scaler fitted exclusively on that fold's train dates."""
    cfg = config or SharedDatasetConfig()
    raw_X, y, origin_closes = _validate_panel_for_shared_dataset(panel)
    issuer_keys, issuer_to_stocks, unknown_stocks = resolve_issuer_keys(
        panel, allow_unknown_issuers=cfg.allow_unknown_issuers
    )

    tuning_set = set(cfg.tuning_unseen_issuers)
    final_set = set(cfg.final_unseen_issuers)
    train_issuers = set(issuer_keys) - tuning_set - final_set
    if not train_issuers:
        raise InsufficientHistoricalDataError("No training issuers available for fold preparation.")

    is_known = np.array([iss in train_issuers for iss in issuer_keys], dtype=bool)
    target_date_arr = np.array(panel.target_dates, dtype=object)

    train_idx = np.flatnonzero(is_known & (target_date_arr <= fold.train_end_date))
    val_idx = np.flatnonzero(
        is_known
        & (target_date_arr >= fold.validation_start_date)
        & (target_date_arr <= fold.validation_end_date)
    )
    test_known_idx = np.flatnonzero(
        is_known
        & (target_date_arr >= fold.test_start_date)
        & (target_date_arr <= fold.test_end_date)
    )
    if len(train_idx) < 1 or len(val_idx) < 1 or len(test_known_idx) < 1:
        raise InsufficientHistoricalDataError(
            f"Fold {fold.fold_id} has an empty train, validation, or known-issuer test partition."
        )

    unseen_tuning_idx = np.array([], dtype=np.intp)
    if tuning_set:
        is_tuning = np.array([iss in tuning_set for iss in issuer_keys], dtype=bool)
        unseen_tuning_idx = np.flatnonzero(
            is_tuning
            & (target_date_arr >= fold.validation_start_date)
            & (target_date_arr <= fold.validation_end_date)
        )
        if len(unseen_tuning_idx) < 1:
            raise InsufficientHistoricalDataError(
                f"Fold {fold.fold_id} has no tuning unseen-issuer samples in validation window."
            )

    unseen_final_idx = np.array([], dtype=np.intp)
    if final_set:
        is_final = np.array([iss in final_set for iss in issuer_keys], dtype=bool)
        unseen_final_idx = np.flatnonzero(
            is_final
            & (target_date_arr >= fold.test_start_date)
            & (target_date_arr <= fold.test_end_date)
        )
        if len(unseen_final_idx) < 1:
            raise InsufficientHistoricalDataError(
                f"Fold {fold.fold_id} has no final unseen-issuer samples in test window."
            )

    scaler = SharedFeatureScaler(feature_names=panel.feature_columns, method=cfg.scaler_method)
    scaler.fit(raw_X[train_idx], feature_names=panel.feature_columns)
    scaled_X = scaler.transform(raw_X, feature_names=panel.feature_columns)

    train_split = _slice_split(
        name="train",
        indices=train_idx,
        scaled_X=scaled_X,
        y=y,
        origin_closes=origin_closes,
        origin_dates=panel.origin_dates,
        target_dates=panel.target_dates,
        stock_keys=panel.stock_keys,
        issuer_keys=issuer_keys,
        exchanges=panel.exchanges,
        weighting_strategy=cfg.weighting_strategy,
    )
    val_split = _slice_split(
        name="validation",
        indices=val_idx,
        scaled_X=scaled_X,
        y=y,
        origin_closes=origin_closes,
        origin_dates=panel.origin_dates,
        target_dates=panel.target_dates,
        stock_keys=panel.stock_keys,
        issuer_keys=issuer_keys,
        exchanges=panel.exchanges,
        weighting_strategy=None,
    )
    test_known_split = _slice_split(
        name="test_known_issuers",
        indices=test_known_idx,
        scaled_X=scaled_X,
        y=y,
        origin_closes=origin_closes,
        origin_dates=panel.origin_dates,
        target_dates=panel.target_dates,
        stock_keys=panel.stock_keys,
        issuer_keys=issuer_keys,
        exchanges=panel.exchanges,
        weighting_strategy=None,
    )
    unseen_tuning_split = (
        _slice_split(
            name="unseen_tuning_validation",
            indices=unseen_tuning_idx,
            scaled_X=scaled_X,
            y=y,
            origin_closes=origin_closes,
            origin_dates=panel.origin_dates,
            target_dates=panel.target_dates,
            stock_keys=panel.stock_keys,
            issuer_keys=issuer_keys,
            exchanges=panel.exchanges,
            weighting_strategy=None,
        )
        if len(unseen_tuning_idx) > 0
        else None
    )
    unseen_final_split = (
        _slice_split(
            name="unseen_final_test",
            indices=unseen_final_idx,
            scaled_X=scaled_X,
            y=y,
            origin_closes=origin_closes,
            origin_dates=panel.origin_dates,
            target_dates=panel.target_dates,
            stock_keys=panel.stock_keys,
            issuer_keys=issuer_keys,
            exchanges=panel.exchanges,
            weighting_strategy=None,
        )
        if len(unseen_final_idx) > 0
        else None
    )

    if not (max(train_split.target_dates) < min(val_split.target_dates)):
        raise MLDataValidationError(f"Fold {fold.fold_id}: train dates reach validation.")
    if not (max(val_split.target_dates) < min(test_known_split.target_dates)):
        raise MLDataValidationError(f"Fold {fold.fold_id}: validation dates reach test.")

    total_known = (
        train_split.sample_count + val_split.sample_count + test_known_split.sample_count
    )
    metadata = SharedDatasetMetadata(
        feature_columns=panel.feature_columns,
        sequence_length=panel.sequence_length,
        boundary_basis="target_date",
        scaler_method=cfg.scaler_method,
        weighting_strategy=cfg.weighting_strategy,
        total_panel_samples=panel.sample_count,
        total_known_issuer_samples=total_known,
        configured_split_ratios={
            "train": float(cfg.train_ratio),
            "validation": float(cfg.validation_ratio),
            "test": float(cfg.test_ratio),
        },
        realized_known_sample_ratios={
            "train": float(train_split.sample_count / total_known),
            "validation": float(val_split.sample_count / total_known),
            "test": float(test_known_split.sample_count / total_known),
        },
        realized_date_counts={
            "train": fold.train_date_count,
            "validation": fold.validation_date_count,
            "test": fold.test_date_count,
        },
        train_target_start_date=min(train_split.target_dates),
        train_target_end_date=max(train_split.target_dates),
        validation_target_start_date=min(val_split.target_dates),
        validation_target_end_date=max(val_split.target_dates),
        test_target_start_date=min(test_known_split.target_dates),
        test_target_end_date=max(test_known_split.target_dates),
        scaler_fit_sample_count=scaler.n_sequences_seen_,
        scaler_fit_observation_count=scaler.n_observations_seen_,
        scaler_fit_max_target_date=max(train_split.target_dates),
        train_issuers=tuple(sorted(train_issuers)),
        tuning_unseen_issuers=cfg.tuning_unseen_issuers,
        final_unseen_issuers=cfg.final_unseen_issuers,
        unknown_issuer_stock_keys=unknown_stocks,
        issuer_to_stocks=issuer_to_stocks,
        skipped_stocks=dict(panel.skipped_stocks),
    )

    return PreparedSharedDataset(
        config=cfg,
        train=train_split,
        validation=val_split,
        test_known_issuers=test_known_split,
        unseen_tuning_validation=unseen_tuning_split,
        unseen_final_test=unseen_final_split,
        feature_scaler=scaler,
        metadata=metadata,
    )


def run_shared_expanding_window_training(
    panel: MultiStockSequencePanel,
    *,
    run_id: str,
    dataset_config: SharedDatasetConfig | None = None,
    training_config: SharedTrainingConfig | None = None,
    wf_config: SharedExpandingWindowConfig | None = None,
) -> SharedExpandingTrainingResult:
    """Train one fresh shared LSTM and fresh fold-only scaler for each expanding date fold."""
    ds_cfg = dataset_config or SharedDatasetConfig()
    tr_cfg = training_config or SharedTrainingConfig(sequence_length=panel.sequence_length)
    wf_cfg = wf_config or SharedExpandingWindowConfig()

    folds = compute_shared_expanding_folds(panel, dataset_config=ds_cfg, wf_config=wf_cfg)
    results: list[SharedTrainingResult] = []
    t_total_0 = time.perf_counter()

    for fold in folds:
        fold_dataset = prepare_shared_fold_dataset(panel, fold=fold, config=ds_cfg)
        fold_result = train_shared_lstm_model(
            fold_dataset,
            run_id=run_id,
            fold_id=fold.fold_id,
            config=tr_cfg,
        )
        results.append(fold_result)

    return SharedExpandingTrainingResult(
        run_id=run_id,
        folds=folds,
        results=tuple(results),
        total_runtime_seconds=float(time.perf_counter() - t_total_0),
    )
