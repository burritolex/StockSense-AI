"""Configuration and dynamic NSE/BSE stock identity models for Phase 4.1 ML."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.data.symbols import IndianExchange, normalize_indian_symbol
from backend.indicators import INDICATOR_COLUMNS
from backend.ml.exceptions import MLConfigurationError

DEFAULT_SEQUENCE_LENGTH = 90
ALTERNATIVE_SEQUENCE_LENGTH = 60

DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15

DEFAULT_ARTIFACT_ROOT = Path("artifacts/models")
DEFAULT_RETURN_EXPERIMENT_ARTIFACT_ROOT = Path("artifacts/models_return_experiment")
DEFAULT_WALK_FORWARD_ARTIFACT_ROOT = Path("artifacts/models_walk_forward")

MARKET_FEATURE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
FEATURE_COLUMNS: tuple[str, ...] = (*MARKET_FEATURE_COLUMNS, *INDICATOR_COLUMNS)
TARGET_COLUMN = "close"

TARGET_TYPE_CLOSE = "close"
TARGET_TYPE_PCT_RETURN = "pct_return"
VALID_TARGET_TYPES: tuple[str, ...] = (TARGET_TYPE_CLOSE, TARGET_TYPE_PCT_RETURN)
TARGET_FORMULAS: dict[str, str] = {
    TARGET_TYPE_CLOSE: "Close(t+1)",
    TARGET_TYPE_PCT_RETURN: "(Close(t+1) - Close(t)) / Close(t)",
}
TARGET_RECONSTRUCTION_FORMULAS: dict[str, str] = {
    TARGET_TYPE_CLOSE: "Predicted_Close(t+1)",
    TARGET_TYPE_PCT_RETURN: "Close(t) * (1 + Predicted_Return(t+1))",
}


@dataclass(frozen=True)
class StockIdentity:
    """Provider-independent canonical identity for an Indian NSE/BSE equity model."""

    exchange: str
    symbol: str
    yahoo_symbol: str

    @property
    def model_key(self) -> str:
        """Return unique artifact namespace isolating exchange + canonical symbol."""
        return f"{self.exchange}__{self.symbol}"

    @classmethod
    def from_symbol(
        cls,
        symbol: str,
        exchange: str | IndianExchange | None = None,
    ) -> StockIdentity:
        """Resolve any valid Indian equity dynamically without a hardcoded whitelist."""
        normalized = normalize_indian_symbol(symbol, exchange=exchange)
        return cls(
            exchange=normalized.exchange.value,
            symbol=normalized.base_symbol,
            yahoo_symbol=normalized.yahoo_symbol,
        )


@dataclass(frozen=True)
class MLDatasetConfig:
    """Configuration controlling lookback window, splits, features, and scaling range."""

    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    train_ratio: float = DEFAULT_TRAIN_RATIO
    validation_ratio: float = DEFAULT_VALIDATION_RATIO
    test_ratio: float = DEFAULT_TEST_RATIO
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    target_column: str = TARGET_COLUMN
    target_type: str = TARGET_TYPE_CLOSE
    feature_range: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if (
            isinstance(self.sequence_length, bool)
            or not isinstance(self.sequence_length, int)
            or self.sequence_length < 1
        ):
            raise MLConfigurationError("sequence_length must be an integer >= 1.")

        for name, ratio in (
            ("train_ratio", self.train_ratio),
            ("validation_ratio", self.validation_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, (int, float))
                or not math.isfinite(float(ratio))
                or float(ratio) <= 0.0
                or float(ratio) >= 1.0
            ):
                raise MLConfigurationError(f"{name} must be strictly between 0.0 and 1.0.")

        total_ratio = float(self.train_ratio) + float(self.validation_ratio) + float(self.test_ratio)
        if not math.isclose(total_ratio, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise MLConfigurationError(
                f"Split ratios must sum to 1.0 (got {total_ratio:.6f})."
            )

        if not self.feature_columns:
            raise MLConfigurationError("feature_columns cannot be empty.")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise MLConfigurationError("feature_columns must not contain duplicate names.")
        if not isinstance(self.target_column, str) or self.target_column not in self.feature_columns:
            raise MLConfigurationError("target_column must be present in feature_columns.")
        if not isinstance(self.target_type, str) or self.target_type not in VALID_TARGET_TYPES:
            raise MLConfigurationError(
                f"target_type must be one of {VALID_TARGET_TYPES} (got {self.target_type!r})."
            )

        if (
            not isinstance(self.feature_range, tuple)
            or len(self.feature_range) != 2
            or any(
                isinstance(bound, bool)
                or not isinstance(bound, (int, float))
                or not math.isfinite(float(bound))
                for bound in self.feature_range
            )
            or float(self.feature_range[0]) >= float(self.feature_range[1])
        ):
            raise MLConfigurationError(
                "feature_range must be a (min, max) tuple of finite numbers with min < max."
            )


def _validate_int_bound(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise MLConfigurationError(f"{name} must be an integer >= {minimum}.")
    return value


def _validate_float_range(
    value: float,
    name: str,
    *,
    min_inclusive: float | None = None,
    min_exclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise MLConfigurationError(f"{name} must be a finite numeric value.")
    val = float(value)
    if min_inclusive is not None and val < min_inclusive:
        raise MLConfigurationError(f"{name} must be >= {min_inclusive}.")
    if min_exclusive is not None and val <= min_exclusive:
        raise MLConfigurationError(f"{name} must be > {min_exclusive}.")
    if max_exclusive is not None and val >= max_exclusive:
        raise MLConfigurationError(f"{name} must be < {max_exclusive}.")
    return val


@dataclass(frozen=True)
class LSTMModelConfig:
    """Architecture and optimizer configuration for per-stock LSTM regressors."""

    lstm_units_first: int = 64
    lstm_units_second: int | None = 32
    dropout_rate: float = 0.2
    learning_rate: float = 0.001

    def __post_init__(self) -> None:
        _validate_int_bound(self.lstm_units_first, "lstm_units_first", 1)
        if self.lstm_units_second is not None:
            _validate_int_bound(self.lstm_units_second, "lstm_units_second", 1)
        _validate_float_range(self.dropout_rate, "dropout_rate", min_inclusive=0.0, max_exclusive=1.0)
        _validate_float_range(self.learning_rate, "learning_rate", min_exclusive=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lstm_units_first": self.lstm_units_first,
            "lstm_units_second": self.lstm_units_second,
            "dropout_rate": float(self.dropout_rate),
            "learning_rate": float(self.learning_rate),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LSTMModelConfig:
        second = payload.get("lstm_units_second")
        return cls(
            lstm_units_first=int(payload["lstm_units_first"]),
            lstm_units_second=int(second) if second is not None else None,
            dropout_rate=float(payload["dropout_rate"]),
            learning_rate=float(payload["learning_rate"]),
        )


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters and artifact storage settings for local CPU LSTM runs."""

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
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT
    model_version: str = "v1"

    def __post_init__(self) -> None:
        _validate_int_bound(self.epochs, "epochs", 1)
        _validate_int_bound(self.batch_size, "batch_size", 1)
        _validate_int_bound(self.early_stopping_patience, "early_stopping_patience", 1)
        _validate_int_bound(self.sequence_length, "sequence_length", 1)
        _validate_int_bound(self.random_seed, "random_seed", 0)
        if not isinstance(self.shuffle_training_batches, bool):
            raise MLConfigurationError("shuffle_training_batches must be a boolean.")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise MLConfigurationError("model_version must be a non-empty string.")
        if isinstance(self.artifact_root, str):
            object.__setattr__(self, "artifact_root", Path(self.artifact_root))
        elif not isinstance(self.artifact_root, Path):
            raise MLConfigurationError("artifact_root must be a Path or path string.")

        # Reuse LSTMModelConfig validation for shared network hyperparameters
        self.to_model_config()

    def to_model_config(self) -> LSTMModelConfig:
        """Build the corresponding LSTMModelConfig."""
        return LSTMModelConfig(
            lstm_units_first=self.lstm_units_first,
            lstm_units_second=self.lstm_units_second,
            dropout_rate=self.dropout_rate,
            learning_rate=self.learning_rate,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize training settings to JSON-safe primitives."""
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
            "model_version": self.model_version,
        }
