"""Isolated research artifact persistence and integrity verification for shared LSTMs (Phase 6.3.2)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.ml.config import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_RETURN_EXPERIMENT_ARTIFACT_ROOT,
    DEFAULT_WALK_FORWARD_ARTIFACT_ROOT,
)
from backend.ml.exceptions import ArtifactPersistenceError, ModelNotFoundError, ScalerUsageError
from backend.ml.shared_dataset import SharedFeatureScaler

DEFAULT_SHARED_ARTIFACT_ROOT = Path("artifacts/models_shared")
MODEL_FILENAME = "model.keras"
METADATA_FILENAME = "metadata.json"

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PROTECTED_PER_STOCK_ROOTS: tuple[Path, ...] = (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_WALK_FORWARD_ARTIFACT_ROOT,
    DEFAULT_RETURN_EXPERIMENT_ARTIFACT_ROOT,
)


def _validate_segment(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value or not _SAFE_SEGMENT_RE.fullmatch(value) or ".." in value:
        raise ArtifactPersistenceError(
            f"Unsafe {field_name} {value!r} cannot be mapped to a shared artifact path."
        )
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_not_per_stock_root(artifact_root: Path) -> None:
    resolved_root = Path(artifact_root).resolve()
    for protected in _PROTECTED_PER_STOCK_ROOTS:
        protected_resolved = protected.resolve()
        if resolved_root == protected_resolved or protected_resolved in resolved_root.parents:
            raise ArtifactPersistenceError(
                f"Shared research artifacts cannot be written inside protected per-stock directory '{protected}'."
            )


def get_shared_artifact_dir(
    run_id: str,
    *,
    fold_id: str | None = None,
    artifact_root: Path = DEFAULT_SHARED_ARTIFACT_ROOT,
) -> Path:
    """Return isolated shared research artifact directory under ``artifacts/models_shared/``."""
    _assert_not_per_stock_root(Path(artifact_root))
    clean_run = _validate_segment(run_id, "run_id")
    base = Path(artifact_root) / clean_run
    if fold_id is not None:
        clean_fold = _validate_segment(fold_id, "fold_id")
        return base / clean_fold
    return base


@dataclass(frozen=True)
class LoadedSharedModelArtifact:
    """Verified loaded shared LSTM model alongside its frozen scaler and metadata."""

    run_id: str
    fold_id: str | None
    model: Any
    feature_scaler: SharedFeatureScaler
    metadata: dict[str, Any]
    artifact_dir: Path
    model_path: Path
    metadata_path: Path


def save_shared_model_artifact(
    *,
    run_id: str,
    model: Any,
    feature_scaler: SharedFeatureScaler,
    metadata: dict[str, Any],
    fold_id: str | None = None,
    artifact_root: Path = DEFAULT_SHARED_ARTIFACT_ROOT,
) -> tuple[Path, Path, Path, str]:
    """Atomically save shared Keras model + metadata with collision protection and SHA-256."""
    if not isinstance(feature_scaler, SharedFeatureScaler) or not feature_scaler.is_fitted:
        raise ArtifactPersistenceError(
            "feature_scaler must be a fitted SharedFeatureScaler before saving shared artifacts."
        )

    artifact_dir = get_shared_artifact_dir(run_id, fold_id=fold_id, artifact_root=artifact_root)
    model_path = artifact_dir / MODEL_FILENAME
    metadata_path = artifact_dir / METADATA_FILENAME

    if model_path.exists() or metadata_path.exists():
        target_label = f"{run_id}/{fold_id}" if fold_id is not None else run_id
        raise ArtifactPersistenceError(
            f"Shared artifact already exists for '{target_label}' at '{artifact_dir}'; "
            "refusing to overwrite existing research artifact."
        )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    tmp_model_path = artifact_dir / f".{MODEL_FILENAME}.tmp.keras"
    tmp_metadata_path = artifact_dir / f".{METADATA_FILENAME}.tmp"

    try:
        model.save(tmp_model_path)
        model_sha256 = _file_sha256(tmp_model_path)

        payload: dict[str, Any] = {
            **metadata,
            "artifact_type": "shared_multi_stock_lstm",
            "run_id": run_id,
            "fold_id": fold_id,
            "model_sha256": model_sha256,
            "feature_scaler": feature_scaler.to_dict(),
        }

        with open(tmp_metadata_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(tmp_model_path, model_path)
        os.replace(tmp_metadata_path, metadata_path)
    except Exception as exc:
        model_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        tmp_model_path.unlink(missing_ok=True)
        tmp_metadata_path.unlink(missing_ok=True)
        raise ArtifactPersistenceError(
            f"Failed to persist shared model artifact for run '{run_id}'."
        ) from exc

    return artifact_dir, model_path, metadata_path, model_sha256


def load_shared_model_artifact(
    run_id: str,
    *,
    fold_id: str | None = None,
    artifact_root: Path = DEFAULT_SHARED_ARTIFACT_ROOT,
) -> LoadedSharedModelArtifact:
    """Verify SHA-256 and metadata integrity, then load shared Keras model and scaler."""
    artifact_dir = get_shared_artifact_dir(run_id, fold_id=fold_id, artifact_root=artifact_root)
    model_path = artifact_dir / MODEL_FILENAME
    metadata_path = artifact_dir / METADATA_FILENAME

    model_exists = model_path.is_file()
    meta_exists = metadata_path.is_file()
    if not model_exists and not meta_exists:
        raise ModelNotFoundError(
            f"No shared model artifact found for run '{run_id}' (fold={fold_id!r})."
        )
    if not model_exists or not meta_exists:
        raise ArtifactPersistenceError(
            f"Incomplete shared model artifact at '{artifact_dir}'."
        )

    try:
        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    except Exception as exc:
        raise ArtifactPersistenceError(
            f"Failed to read shared metadata at '{metadata_path}'."
        ) from exc

    if metadata.get("run_id") != run_id or metadata.get("fold_id") != fold_id:
        raise ArtifactPersistenceError(
            f"Shared artifact identity mismatch: expected run_id={run_id!r}, fold_id={fold_id!r}."
        )

    expected_sha = metadata.get("model_sha256")
    if not isinstance(expected_sha, str) or _file_sha256(model_path) != expected_sha:
        raise ArtifactPersistenceError(
            f"Model checksum mismatch at '{model_path}'; artifact may be corrupted or tampered."
        )

    try:
        feature_scaler = SharedFeatureScaler.from_dict(metadata["feature_scaler"])
    except (KeyError, TypeError, ValueError, ScalerUsageError) as exc:
        raise ArtifactPersistenceError("Corrupted feature_scaler metadata in shared artifact.") from exc

    if metadata.get("feature_columns") != list(feature_scaler.feature_names):
        raise ArtifactPersistenceError(
            "Shared artifact feature_columns do not match persisted feature_scaler ordering."
        )

    import keras

    try:
        model = keras.models.load_model(model_path)
    except Exception as exc:
        raise ArtifactPersistenceError(f"Failed to load Keras model at '{model_path}'.") from exc

    return LoadedSharedModelArtifact(
        run_id=run_id,
        fold_id=fold_id,
        model=model,
        feature_scaler=feature_scaler,
        metadata=metadata,
        artifact_dir=artifact_dir,
        model_path=model_path,
        metadata_path=metadata_path,
    )
