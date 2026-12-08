"""Stock-isolated LSTM model, scaler, and metadata persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.ml.config import DEFAULT_ARTIFACT_ROOT, StockIdentity
from backend.ml.exceptions import ArtifactPersistenceError, ModelNotFoundError, ScalerUsageError
from backend.ml.preprocessing import StockMinMaxScaler

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MODEL_FILENAME = "model.keras"
METADATA_FILENAME = "metadata.json"


def _validate_path_segment(value: str, field_name: str) -> str:
    if not value or not _SAFE_SEGMENT_RE.fullmatch(value) or ".." in value:
        raise ArtifactPersistenceError(
            f"Unsafe {field_name} '{value}' cannot be mapped to an artifact path."
        )
    return value


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for an artifact file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_stock_artifact_dir(
    identity: StockIdentity,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> Path:
    """Return isolated artifact directory: artifacts/models/{exchange}/{canonical_symbol}/."""
    exchange_dir = _validate_path_segment(identity.exchange, "exchange")
    symbol_dir = _validate_path_segment(identity.symbol, "symbol")
    return Path(artifact_root) / exchange_dir / symbol_dir


@dataclass(frozen=True)
class LoadedStockModelArtifact:
    """Loaded per-stock LSTM model alongside its bound scalers and metadata."""

    identity: StockIdentity
    model: Any
    feature_scaler: StockMinMaxScaler
    target_scaler: StockMinMaxScaler
    metadata: dict[str, Any]
    artifact_dir: Path
    model_path: Path
    metadata_path: Path


def save_stock_model_artifact(
    *,
    identity: StockIdentity,
    model: Any,
    feature_scaler: StockMinMaxScaler,
    target_scaler: StockMinMaxScaler,
    metadata: dict[str, Any],
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> tuple[Path, Path, Path]:
    """Persist per-stock Keras model and atomic JSON metadata without partial writes."""
    if not feature_scaler.is_fitted or not target_scaler.is_fitted:
        raise ArtifactPersistenceError("Both feature and target scalers must be fitted before saving artifacts.")
    if feature_scaler.identity.model_key != identity.model_key:
        raise ArtifactPersistenceError(
            f"Feature scaler identity '{feature_scaler.identity.model_key}' does not match '{identity.model_key}'."
        )
    if target_scaler.identity.model_key != identity.model_key:
        raise ArtifactPersistenceError(
            f"Target scaler identity '{target_scaler.identity.model_key}' does not match '{identity.model_key}'."
        )

    artifact_dir = get_stock_artifact_dir(identity, artifact_root=artifact_root)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifact_dir / MODEL_FILENAME
    tmp_model_path = artifact_dir / f".{MODEL_FILENAME}.tmp.keras"
    backup_model_path = artifact_dir / f".{MODEL_FILENAME}.bak"
    metadata_path = artifact_dir / METADATA_FILENAME
    tmp_metadata_path = artifact_dir / f".{METADATA_FILENAME}.tmp"

    model_replaced = False
    try:
        # Stage both temporary artifacts before touching either live file
        model.save(tmp_model_path)
        model_sha256 = _file_sha256(tmp_model_path)

        payload: dict[str, Any] = {
            **metadata,
            "model_key": identity.model_key,
            "exchange": identity.exchange,
            "symbol": identity.symbol,
            "yahoo_symbol": identity.yahoo_symbol,
            "model_sha256": model_sha256,
            "feature_scaler": feature_scaler.to_dict(),
            "target_scaler": target_scaler.to_dict(),
        }

        with open(tmp_metadata_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())

        if model_path.exists():
            os.replace(model_path, backup_model_path)

        os.replace(tmp_model_path, model_path)
        model_replaced = True
        os.replace(tmp_metadata_path, metadata_path)

        if backup_model_path.exists():
            backup_model_path.unlink(missing_ok=True)
    except Exception as exc:
        if model_replaced:
            if backup_model_path.exists():
                os.replace(backup_model_path, model_path)
            else:
                model_path.unlink(missing_ok=True)
        elif backup_model_path.exists() and not model_path.exists():
            os.replace(backup_model_path, model_path)

        for leftover in (tmp_model_path, tmp_metadata_path, backup_model_path):
            if leftover.exists():
                leftover.unlink(missing_ok=True)
        raise ArtifactPersistenceError(
            f"Failed to persist model artifacts for '{identity.model_key}'."
        ) from exc

    return artifact_dir, model_path, metadata_path


def _read_and_verify_artifact_metadata(
    identity: StockIdentity,
    *,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> tuple[Path, Path, Path, dict[str, Any], StockMinMaxScaler, StockMinMaxScaler]:
    """Validate artifact presence, metadata schema, scaler identities, and SHA-256."""
    artifact_dir = get_stock_artifact_dir(identity, artifact_root=artifact_root)
    model_path = artifact_dir / MODEL_FILENAME
    metadata_path = artifact_dir / METADATA_FILENAME

    model_exists = model_path.is_file()
    meta_exists = metadata_path.is_file()
    if not model_exists and not meta_exists:
        raise ModelNotFoundError(
            f"No trained LSTM model exists for '{identity.model_key}'."
        )
    if not model_exists or not meta_exists:
        raise ArtifactPersistenceError(
            f"Incomplete model artifact found for '{identity.model_key}'; retrain before predicting."
        )

    try:
        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    except Exception as exc:
        raise ArtifactPersistenceError(
            f"Failed to read model metadata for '{identity.model_key}'."
        ) from exc

    stored_key = metadata.get("model_key")
    if stored_key != identity.model_key:
        raise ArtifactPersistenceError(
            f"Artifact identity mismatch: expected '{identity.model_key}', found '{stored_key}'."
        )

    try:
        feature_scaler = StockMinMaxScaler.from_dict(metadata["feature_scaler"])
        target_scaler = StockMinMaxScaler.from_dict(metadata["target_scaler"])
    except (KeyError, TypeError, ValueError, ScalerUsageError) as exc:
        raise ArtifactPersistenceError(
            f"Corrupted scaler metadata in artifact for '{identity.model_key}'."
        ) from exc

    if (
        feature_scaler.identity.model_key != identity.model_key
        or target_scaler.identity.model_key != identity.model_key
    ):
        raise ArtifactPersistenceError(
            f"Persisted scaler identities do not match '{identity.model_key}'."
        )

    expected_sha = metadata.get("model_sha256")
    if not isinstance(expected_sha, str) or _file_sha256(model_path) != expected_sha:
        raise ArtifactPersistenceError(
            f"Model checksum mismatch for '{identity.model_key}'; artifact may be corrupted or mismatched."
        )

    return artifact_dir, model_path, metadata_path, metadata, feature_scaler, target_scaler


def inspect_stock_model_artifact(
    identity: StockIdentity,
    *,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> dict[str, Any]:
    """Verify and return metadata for a saved stock model without loading Keras weights."""
    _dir, _model_path, _meta_path, metadata, _feat, _tgt = _read_and_verify_artifact_metadata(
        identity,
        artifact_root=artifact_root,
    )
    return metadata


def load_stock_model_artifact(
    identity: StockIdentity,
    *,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> LoadedStockModelArtifact:
    """Load and verify per-stock LSTM model, scalers, and metadata from isolated storage."""
    (
        artifact_dir,
        model_path,
        metadata_path,
        metadata,
        feature_scaler,
        target_scaler,
    ) = _read_and_verify_artifact_metadata(
        identity,
        artifact_root=artifact_root,
    )

    import keras

    try:
        model = keras.models.load_model(model_path)
    except Exception as exc:
        raise ArtifactPersistenceError(
            f"Failed to load Keras model file for '{identity.model_key}'."
        ) from exc

    return LoadedStockModelArtifact(
        identity=identity,
        model=model,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        metadata=metadata,
        artifact_dir=artifact_dir,
        model_path=model_path,
        metadata_path=metadata_path,
    )


_PROTECTED_METADATA_UPDATE_KEYS: frozenset[str] = frozenset(
    {
        "model_key",
        "exchange",
        "symbol",
        "yahoo_symbol",
        "model_sha256",
        "feature_scaler",
        "target_scaler",
        "test_dates",
        "evaluation_metrics",
    }
)


def update_stock_artifact_evaluation_metadata(
    identity: StockIdentity,
    evaluation: Any,
    *,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Verify artifact integrity and atomically persist test dates and evaluation metrics."""
    if extra_metadata is not None:
        if not isinstance(extra_metadata, dict):
            raise ArtifactPersistenceError("extra_metadata must be a dictionary when provided.")
        collisions = sorted(set(extra_metadata.keys()) & _PROTECTED_METADATA_UPDATE_KEYS)
        if collisions:
            raise ArtifactPersistenceError(
                f"extra_metadata cannot overwrite protected metadata key(s): {', '.join(collisions)}."
            )

    (
        artifact_dir,
        _model_path,
        metadata_path,
        metadata,
        _feature_scaler,
        _target_scaler,
    ) = _read_and_verify_artifact_metadata(
        identity,
        artifact_root=artifact_root,
    )

    if getattr(evaluation.identity, "model_key", None) != identity.model_key:
        raise ArtifactPersistenceError(
            f"Evaluation identity '{getattr(evaluation.identity, 'model_key', None)}' does not match '{identity.model_key}'."
        )

    evaluation_payload: dict[str, Any] = {
        "target_type": getattr(evaluation, "target_type", metadata.get("target_type", "close")),
        "sample_count": int(evaluation.lstm_metrics.sample_count),
        "lstm_metrics_inr": {
            "rmse_inr": float(evaluation.lstm_metrics.rmse_inr),
            "mae_inr": float(evaluation.lstm_metrics.mae_inr),
            "mape_percent": (
                float(evaluation.lstm_metrics.mape_percent)
                if evaluation.lstm_metrics.mape_percent is not None
                else None
            ),
        },
        "baseline_metrics_inr": {
            "rmse_inr": float(evaluation.baseline_metrics.rmse_inr),
            "mae_inr": float(evaluation.baseline_metrics.mae_inr),
            "mape_percent": (
                float(evaluation.baseline_metrics.mape_percent)
                if evaluation.baseline_metrics.mape_percent is not None
                else None
            ),
        },
        "rmse_improvement_vs_baseline_inr": float(evaluation.rmse_improvement_vs_baseline_inr),
        "mae_improvement_vs_baseline_inr": float(evaluation.mae_improvement_vs_baseline_inr),
    }

    lstm_ret = getattr(evaluation, "lstm_return_metrics", None)
    base_ret = getattr(evaluation, "baseline_return_metrics", None)
    if lstm_ret is not None and base_ret is not None:
        evaluation_payload["lstm_return_metrics"] = {
            "rmse": float(lstm_ret.rmse),
            "mae": float(lstm_ret.mae),
            "sample_count": int(lstm_ret.sample_count),
        }
        evaluation_payload["baseline_return_metrics"] = {
            "rmse": float(base_ret.rmse),
            "mae": float(base_ret.mae),
            "sample_count": int(base_ret.sample_count),
        }

    updated_metadata = {
        **metadata,
        "test_dates": [rec.target_date.isoformat() for rec in evaluation.records],
        "evaluation_metrics": evaluation_payload,
    }
    if extra_metadata:
        updated_metadata.update(extra_metadata)

    tmp_metadata_path = artifact_dir / f".{METADATA_FILENAME}.tmp"
    try:
        with open(tmp_metadata_path, "w", encoding="utf-8") as fh:
            json.dump(updated_metadata, fh, indent=2, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_metadata_path, metadata_path)
    except Exception as exc:
        if tmp_metadata_path.exists():
            tmp_metadata_path.unlink(missing_ok=True)
        raise ArtifactPersistenceError(
            f"Failed to update evaluation metadata for '{identity.model_key}'."
        ) from exc

    return metadata_path
