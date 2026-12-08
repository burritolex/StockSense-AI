"""Per-stock LSTM training orchestration for StockSense AI (Phase 4.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.ml.artifacts import save_stock_model_artifact
from backend.ml.config import (
    TARGET_FORMULAS,
    TARGET_RECONSTRUCTION_FORMULAS,
    StockIdentity,
    TrainingConfig,
)
from backend.ml.dataset import PreparedStockDataset
from backend.ml.exceptions import ModelTrainingError
from backend.ml.model import build_lstm_model, set_reproducible_seeds


@dataclass(frozen=True)
class TrainingResult:
    """Structured outcome from training one stock-isolated LSTM model."""

    identity: StockIdentity
    model_version: str
    trained_at_utc: str
    sequence_length: int
    num_features: int
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    final_train_loss: float
    training_history: dict[str, list[float]]
    artifact_dir: Path
    model_path: Path
    metadata_path: Path
    model: Any


def _validate_prepared_dataset_for_training(
    dataset: PreparedStockDataset,
    config: TrainingConfig,
) -> tuple[int, int]:
    if not isinstance(dataset, PreparedStockDataset):
        raise ModelTrainingError("dataset must be a PreparedStockDataset instance.")

    if dataset.config.sequence_length != config.sequence_length:
        raise ModelTrainingError(
            f"Prepared dataset sequence_length ({dataset.config.sequence_length}) does not match "
            f"TrainingConfig.sequence_length ({config.sequence_length})."
        )

    if not dataset.feature_scaler.is_fitted or not dataset.target_scaler.is_fitted:
        raise ModelTrainingError("Prepared dataset scalers must already be fitted on training data.")

    if (
        dataset.feature_scaler.identity.model_key != dataset.identity.model_key
        or dataset.target_scaler.identity.model_key != dataset.identity.model_key
    ):
        raise ModelTrainingError("Dataset scaler identities do not match dataset.identity.")

    num_features = len(dataset.config.feature_columns)
    seq_len = dataset.config.sequence_length

    for split_name, split in (("train", dataset.train), ("validation", dataset.validation)):
        if split.sample_count < 1:
            raise ModelTrainingError(f"Prepared '{split_name}' split cannot be empty.")
        if split.X.ndim != 3 or split.X.shape[1:] != (seq_len, num_features):
            raise ModelTrainingError(
                f"Prepared '{split_name}' X shape {split.X.shape} does not match expected (N, {seq_len}, {num_features})."
            )
        if split.y.ndim != 1 or split.y.shape[0] != split.X.shape[0]:
            raise ModelTrainingError(
                f"Prepared '{split_name}' y shape {split.y.shape} does not align with X samples ({split.X.shape[0]})."
            )
        if not np.isfinite(split.X).all() or not np.isfinite(split.y).all():
            raise ModelTrainingError(
                f"Prepared '{split_name}' split contains NaN or infinite values."
            )

    return seq_len, num_features


def train_stock_lstm_model(
    dataset: PreparedStockDataset,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Train one stock-isolated LSTM model using only train/validation splits.

    Never refits Phase 4.1 scalers and never accesses ``dataset.test``.
    """
    cfg = config if config is not None else TrainingConfig(sequence_length=dataset.config.sequence_length)
    seq_len, num_features = _validate_prepared_dataset_for_training(dataset, cfg)

    set_reproducible_seeds(cfg.random_seed)
    model = build_lstm_model(
        sequence_length=seq_len,
        num_features=num_features,
        config=cfg.to_model_config(),
    )

    from keras import callbacks

    early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=cfg.early_stopping_patience,
        restore_best_weights=True,
        mode="min",
    )

    fit_history = model.fit(
        dataset.train.X,
        dataset.train.y,
        validation_data=(dataset.validation.X, dataset.validation.y),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle_training_batches,
        callbacks=[early_stopping],
        verbose=0,
    )

    training_history: dict[str, list[float]] = {
        key: [float(val) for val in values]
        for key, values in fit_history.history.items()
    }
    val_losses = training_history.get("val_loss", [])
    train_losses = training_history.get("loss", [])
    if not val_losses or not train_losses:
        raise ModelTrainingError("Training did not record validation/training loss history.")

    best_idx = int(np.argmin(val_losses))
    best_epoch = best_idx + 1
    best_val_loss = float(val_losses[best_idx])
    final_train_loss = float(train_losses[-1])
    epochs_trained = len(val_losses)
    trained_at_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    total_samples = dataset.metadata.total_samples
    if total_samples < 1:
        raise ModelTrainingError("Dataset metadata total_samples must be at least 1.")
    configured_split_ratios = {
        "train": float(dataset.config.train_ratio),
        "validation": float(dataset.config.validation_ratio),
        "test": float(dataset.config.test_ratio),
    }
    realized_split_ratios = {
        "train": float(dataset.metadata.train_samples / total_samples),
        "validation": float(dataset.metadata.validation_samples / total_samples),
        "test": float(dataset.metadata.test_samples / total_samples),
    }
    if not math.isclose(
        sum(realized_split_ratios.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ModelTrainingError(
            f"Realized split ratios {realized_split_ratios} do not sum to 1.0."
        )

    metadata_payload: dict[str, Any] = {
        "model_version": cfg.model_version,
        "trained_at_utc": trained_at_utc,
        "architecture": "LSTM",
        "sequence_length": seq_len,
        "num_features": num_features,
        "feature_columns": list(dataset.config.feature_columns),
        "target_column": dataset.config.target_column,
        "target_type": dataset.config.target_type,
        "target_formula": TARGET_FORMULAS[dataset.config.target_type],
        "reconstruction_formula": TARGET_RECONSTRUCTION_FORMULAS[dataset.config.target_type],
        "split_ratios": dict(realized_split_ratios),
        "configured_split_ratios": configured_split_ratios,
        "realized_split_ratios": realized_split_ratios,
        "model_config": cfg.to_model_config().to_dict(),
        "training_config": cfg.to_dict(),
        "dataset_metadata": dataset.metadata.to_dict(),
        "training_history": training_history,
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": final_train_loss,
    }

    artifact_dir, model_path, metadata_path = save_stock_model_artifact(
        identity=dataset.identity,
        model=model,
        feature_scaler=dataset.feature_scaler,
        target_scaler=dataset.target_scaler,
        metadata=metadata_payload,
        artifact_root=cfg.artifact_root,
    )

    return TrainingResult(
        identity=dataset.identity,
        model_version=cfg.model_version,
        trained_at_utc=trained_at_utc,
        sequence_length=seq_len,
        num_features=num_features,
        epochs_trained=epochs_trained,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        final_train_loss=final_train_loss,
        training_history=training_history,
        artifact_dir=artifact_dir,
        model_path=model_path,
        metadata_path=metadata_path,
        model=model,
    )
