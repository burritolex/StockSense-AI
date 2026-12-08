"""Issuer-aware, leakage-safe multi-stock dataset preparation for shared LSTM research (Phase 6.3.1)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date as DateType
from datetime import datetime
from typing import Any

import numpy as np

from backend.ml.config import DEFAULT_TEST_RATIO, DEFAULT_TRAIN_RATIO, DEFAULT_VALIDATION_RATIO
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
    ScalerUsageError,
)
from backend.ml.shared_features import MultiStockSequencePanel

VALID_SCALER_METHODS: tuple[str, ...] = ("robust", "standard")
VALID_WEIGHTING_STRATEGIES: tuple[str, ...] = ("equal_issuer", "inverse_stock_count", "uniform")
_UNKNOWN_ISSUER_PREFIX = "UNKNOWN_ISSUER__"
_BOUNDARY_BASIS = "target_date"


def _contains_boolean_values(arr: np.ndarray) -> bool:
    return bool(
        arr.dtype == np.bool_
        or (arr.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in arr.flat))
    )


def _validate_finite_tensor(
    values: np.ndarray,
    *,
    allowed_ndims: tuple[int, ...],
    expected_features: int | None,
    context: str,
) -> np.ndarray:
    raw = np.asarray(values)
    if _contains_boolean_values(raw):
        raise MLDataValidationError(f"{context} cannot contain boolean values.")

    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MLDataValidationError(f"{context} must contain numeric values.") from exc

    if arr.ndim not in allowed_ndims:
        raise MLDataValidationError(
            f"{context} must have dimensionality in {allowed_ndims} (got {arr.ndim})."
        )
    if arr.shape[0] == 0:
        raise MLDataValidationError(f"{context} cannot be empty.")
    if any(dim <= 0 for dim in arr.shape):
        raise MLDataValidationError(f"{context} cannot have zero-sized dimensions (shape={arr.shape}).")
    if expected_features is not None and arr.shape[-1] != expected_features:
        raise MLDataValidationError(
            f"{context} expected {expected_features} feature(s), got {arr.shape[-1]}."
        )
    if not np.isfinite(arr).all():
        raise MLDataValidationError(f"{context} contains NaN or infinite values.")
    return arr


@dataclass
class SharedFeatureScaler:
    """Stock-agnostic training-only scaler for dimensionless sequence features.

    Supports ``"robust"`` (median/IQR) and ``"standard"`` (mean/std) normalization in pure NumPy.
    Refuses refitting once fitted and refuses transforming with mismatched feature ordering.
    """

    feature_names: tuple[str, ...]
    method: str = "robust"
    is_fitted: bool = False
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    n_sequences_seen_: int = 0
    n_observations_seen_: int = 0

    def __post_init__(self) -> None:
        if not self.feature_names or not all(
            isinstance(col, str) and bool(col.strip()) for col in self.feature_names
        ):
            raise MLConfigurationError("feature_names must contain non-empty feature strings.")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise MLConfigurationError("feature_names cannot contain duplicates.")
        if self.method not in VALID_SCALER_METHODS:
            raise MLConfigurationError(
                f"Scaler method must be one of {VALID_SCALER_METHODS} (got {self.method!r})."
            )

    def _validate_feature_order(self, feature_names: tuple[str, ...] | list[str] | None) -> None:
        if feature_names is not None and tuple(feature_names) != self.feature_names:
            raise ScalerUsageError(
                f"Feature column ordering mismatch: expected {self.feature_names}, got {tuple(feature_names)}."
            )

    def fit(
        self,
        X: np.ndarray,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> SharedFeatureScaler:
        """Fit scaler parameters exclusively on training feature observations."""
        if self.is_fitted:
            raise ScalerUsageError("SharedFeatureScaler is already fitted and cannot be refitted.")
        self._validate_feature_order(feature_names)

        arr = _validate_finite_tensor(
            X,
            allowed_ndims=(2, 3),
            expected_features=len(self.feature_names),
            context="SharedFeatureScaler.fit(X)",
        )
        flat = arr.reshape(-1, len(self.feature_names))

        if self.method == "robust":
            center = np.median(flat, axis=0)
            q75 = np.percentile(flat, 75.0, axis=0)
            q25 = np.percentile(flat, 25.0, axis=0)
            spread = q75 - q25
        else:
            center = np.mean(flat, axis=0)
            spread = np.std(flat, axis=0, ddof=0)

        safe_scale = np.where(spread > 1e-12, spread, 1.0).astype(np.float64)
        self.center_ = np.ascontiguousarray(center, dtype=np.float64)
        self.scale_ = np.ascontiguousarray(safe_scale, dtype=np.float64)
        self.n_sequences_seen_ = int(arr.shape[0])
        self.n_observations_seen_ = int(flat.shape[0])
        self.is_fitted = True
        return self

    def transform(
        self,
        X: np.ndarray,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        """Apply frozen training parameters to transform 2D or 3D feature arrays."""
        if not self.is_fitted or self.center_ is None or self.scale_ is None:
            raise ScalerUsageError("SharedFeatureScaler must be fitted before calling transform().")
        self._validate_feature_order(feature_names)

        arr = _validate_finite_tensor(
            X,
            allowed_ndims=(2, 3),
            expected_features=len(self.feature_names),
            context="SharedFeatureScaler.transform(X)",
        )
        transformed = ((arr - self.center_) / self.scale_).astype(np.float64)
        if not np.isfinite(transformed).all():
            raise MLDataValidationError("Transformed feature array contains non-finite values.")
        return np.ascontiguousarray(transformed, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted parameters cleanly for model metadata persistence."""
        if not self.is_fitted or self.center_ is None or self.scale_ is None:
            raise ScalerUsageError("Cannot serialize an unfitted SharedFeatureScaler.")
        return {
            "method": self.method,
            "feature_names": list(self.feature_names),
            "n_sequences_seen": self.n_sequences_seen_,
            "n_observations_seen": self.n_observations_seen_,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SharedFeatureScaler:
        """Restore a fitted SharedFeatureScaler from serialized metadata."""
        feature_names = tuple(payload["feature_names"])
        scaler = cls(feature_names=feature_names, method=str(payload["method"]))
        center = np.asarray(payload["center"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        if (
            center.shape != (len(feature_names),)
            or scale.shape != (len(feature_names),)
            or not np.isfinite(center).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0.0)
        ):
            raise ScalerUsageError("Invalid center or scale parameters in serialized SharedFeatureScaler.")
        scaler.center_ = np.ascontiguousarray(center, dtype=np.float64)
        scaler.scale_ = np.ascontiguousarray(scale, dtype=np.float64)
        scaler.n_sequences_seen_ = int(payload["n_sequences_seen"])
        scaler.n_observations_seen_ = int(payload["n_observations_seen"])
        scaler.is_fitted = True
        return scaler


@dataclass(frozen=True)
class SharedDatasetConfig:
    """Configuration for global chronological splitting, issuer partitions, scaling, and weighting."""

    train_ratio: float = DEFAULT_TRAIN_RATIO
    validation_ratio: float = DEFAULT_VALIDATION_RATIO
    test_ratio: float = DEFAULT_TEST_RATIO
    scaler_method: str = "robust"
    weighting_strategy: str = "equal_issuer"
    allow_unknown_issuers: bool = False
    tuning_unseen_issuers: tuple[str, ...] = ()
    final_unseen_issuers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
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
            raise MLConfigurationError(f"Split ratios must sum to 1.0 (got {total_ratio:.6f}).")

        if self.scaler_method not in VALID_SCALER_METHODS:
            raise MLConfigurationError(
                f"scaler_method must be one of {VALID_SCALER_METHODS} (got {self.scaler_method!r})."
            )
        if self.weighting_strategy not in VALID_WEIGHTING_STRATEGIES:
            raise MLConfigurationError(
                f"weighting_strategy must be one of {VALID_WEIGHTING_STRATEGIES} "
                f"(got {self.weighting_strategy!r})."
            )
        if not isinstance(self.allow_unknown_issuers, bool):
            raise MLConfigurationError("allow_unknown_issuers must be a boolean.")

        normalized_tuning = tuple(
            str(s).strip().upper() for s in self.tuning_unseen_issuers if str(s).strip()
        )
        normalized_final = tuple(
            str(s).strip().upper() for s in self.final_unseen_issuers if str(s).strip()
        )
        if len(normalized_tuning) != len(self.tuning_unseen_issuers):
            raise MLConfigurationError("tuning_unseen_issuers cannot contain empty identifiers.")
        if len(normalized_final) != len(self.final_unseen_issuers):
            raise MLConfigurationError("final_unseen_issuers cannot contain empty identifiers.")

        overlap = set(normalized_tuning) & set(normalized_final)
        if overlap:
            raise MLConfigurationError(
                f"tuning_unseen_issuers and final_unseen_issuers must be disjoint (overlap: {sorted(overlap)})."
            )

        object.__setattr__(self, "tuning_unseen_issuers", normalized_tuning)
        object.__setattr__(self, "final_unseen_issuers", normalized_final)


@dataclass(frozen=True)
class SharedDatasetSplit:
    """One chronological/issuer partition of scaled sequences alongside exact provenance metadata."""

    name: str
    X: np.ndarray
    y: np.ndarray
    sample_weights: np.ndarray
    origin_closes: np.ndarray
    origin_dates: tuple[DateType, ...]
    target_dates: tuple[DateType, ...]
    stock_keys: tuple[str, ...]
    issuer_keys: tuple[str, ...]
    exchanges: tuple[str, ...]
    counts_per_stock: dict[str, int]
    counts_per_issuer: dict[str, int]

    @property
    def sample_count(self) -> int:
        return int(self.y.shape[0])


@dataclass(frozen=True)
class SharedDatasetMetadata:
    """Comprehensive audit trail for shared multi-stock splits, issuers, and scaling."""

    feature_columns: tuple[str, ...]
    sequence_length: int
    boundary_basis: str
    scaler_method: str
    weighting_strategy: str
    total_panel_samples: int
    total_known_issuer_samples: int
    configured_split_ratios: dict[str, float]
    realized_known_sample_ratios: dict[str, float]
    realized_date_counts: dict[str, int]
    train_target_start_date: DateType
    train_target_end_date: DateType
    validation_target_start_date: DateType
    validation_target_end_date: DateType
    test_target_start_date: DateType
    test_target_end_date: DateType
    scaler_fit_sample_count: int
    scaler_fit_observation_count: int
    scaler_fit_max_target_date: DateType
    train_issuers: tuple[str, ...]
    tuning_unseen_issuers: tuple[str, ...]
    final_unseen_issuers: tuple[str, ...]
    unknown_issuer_stock_keys: tuple[str, ...]
    issuer_to_stocks: dict[str, tuple[str, ...]]
    skipped_stocks: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": list(self.feature_columns),
            "sequence_length": self.sequence_length,
            "boundary_basis": self.boundary_basis,
            "scaler_method": self.scaler_method,
            "weighting_strategy": self.weighting_strategy,
            "total_panel_samples": self.total_panel_samples,
            "total_known_issuer_samples": self.total_known_issuer_samples,
            "configured_split_ratios": dict(self.configured_split_ratios),
            "realized_known_sample_ratios": dict(self.realized_known_sample_ratios),
            "realized_date_counts": dict(self.realized_date_counts),
            "train_target_start_date": self.train_target_start_date.isoformat(),
            "train_target_end_date": self.train_target_end_date.isoformat(),
            "validation_target_start_date": self.validation_target_start_date.isoformat(),
            "validation_target_end_date": self.validation_target_end_date.isoformat(),
            "test_target_start_date": self.test_target_start_date.isoformat(),
            "test_target_end_date": self.test_target_end_date.isoformat(),
            "scaler_fit_sample_count": self.scaler_fit_sample_count,
            "scaler_fit_observation_count": self.scaler_fit_observation_count,
            "scaler_fit_max_target_date": self.scaler_fit_max_target_date.isoformat(),
            "train_issuers": list(self.train_issuers),
            "tuning_unseen_issuers": list(self.tuning_unseen_issuers),
            "final_unseen_issuers": list(self.final_unseen_issuers),
            "unknown_issuer_stock_keys": list(self.unknown_issuer_stock_keys),
            "issuer_to_stocks": {k: list(v) for k, v in self.issuer_to_stocks.items()},
            "skipped_stocks": dict(self.skipped_stocks),
        }


@dataclass(frozen=True)
class PreparedSharedDataset:
    """Complete leakage-safe multi-stock shared dataset ready for Phase 6.3.2 LSTM training."""

    config: SharedDatasetConfig
    train: SharedDatasetSplit
    validation: SharedDatasetSplit
    test_known_issuers: SharedDatasetSplit
    unseen_tuning_validation: SharedDatasetSplit | None
    unseen_final_test: SharedDatasetSplit | None
    feature_scaler: SharedFeatureScaler
    metadata: SharedDatasetMetadata


def resolve_issuer_keys(
    panel: MultiStockSequencePanel,
    *,
    allow_unknown_issuers: bool = False,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Map every sample to an issuer key, uniting dual-listed tickers without inventing mappings."""
    n = panel.sample_count
    if len(panel.stock_keys) != n or len(panel.issuer_symbols) != n:
        raise MLDataValidationError("Panel stock_keys and issuer_symbols lengths do not match sample_count.")

    resolved_issuers: list[str] = []
    issuer_stock_sets: dict[str, set[str]] = {}
    unknown_stock_keys: set[str] = set()

    for stock_key, raw_issuer in zip(panel.stock_keys, panel.issuer_symbols):
        if not isinstance(stock_key, str) or not stock_key.strip():
            raise MLDataValidationError("Panel contains an empty or invalid stock_key.")

        cleaned_issuer = raw_issuer.strip().upper() if isinstance(raw_issuer, str) else ""
        if cleaned_issuer:
            issuer_key = cleaned_issuer
        else:
            if not allow_unknown_issuers:
                raise MLDataValidationError(
                    f"Missing issuer identifier for stock listing '{stock_key}'."
                )
            issuer_key = f"{_UNKNOWN_ISSUER_PREFIX}{stock_key}"
            unknown_stock_keys.add(stock_key)

        resolved_issuers.append(issuer_key)
        issuer_stock_sets.setdefault(issuer_key, set()).add(stock_key)

    issuer_to_stocks = {k: tuple(sorted(v)) for k, v in sorted(issuer_stock_sets.items())}
    return tuple(resolved_issuers), issuer_to_stocks, tuple(sorted(unknown_stock_keys))


def compute_sample_weights(
    stock_keys: tuple[str, ...],
    issuer_keys: tuple[str, ...],
    *,
    strategy: str = "equal_issuer",
) -> np.ndarray:
    """Compute normalized per-sample weights without duplicating any sequence."""
    if strategy not in VALID_WEIGHTING_STRATEGIES:
        raise MLConfigurationError(
            f"weighting_strategy must be one of {VALID_WEIGHTING_STRATEGIES} (got {strategy!r})."
        )
    n = len(stock_keys)
    if n == 0 or len(issuer_keys) != n:
        raise MLDataValidationError("stock_keys and issuer_keys must be non-empty and have equal length.")

    if strategy == "uniform":
        return np.ones(n, dtype=np.float64)

    keys = issuer_keys if strategy == "equal_issuer" else stock_keys
    counts = Counter(keys)
    n_groups = len(counts)
    weights = np.array([n / (n_groups * counts[k]) for k in keys], dtype=np.float64)
    return np.ascontiguousarray(weights, dtype=np.float64)


def _validate_panel_for_shared_dataset(panel: MultiStockSequencePanel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(panel, MultiStockSequencePanel):
        raise MLDataValidationError("panel must be a MultiStockSequencePanel instance.")

    n = panel.sample_count
    if n < 3:
        raise InsufficientHistoricalDataError(
            f"MultiStockSequencePanel has {n} sequence(s); need at least 3 for train/val/test."
        )

    X = _validate_finite_tensor(
        panel.X,
        allowed_ndims=(3,),
        expected_features=len(panel.feature_columns),
        context="panel.X",
    )
    y = _validate_finite_tensor(
        panel.y,
        allowed_ndims=(1,),
        expected_features=None,
        context="panel.y",
    )
    origin_closes = _validate_finite_tensor(
        panel.origin_closes,
        allowed_ndims=(1,),
        expected_features=None,
        context="panel.origin_closes",
    )

    if X.shape != (n, panel.sequence_length, len(panel.feature_columns)):
        raise MLDataValidationError(
            f"panel.X shape {X.shape} does not match ({n}, {panel.sequence_length}, {len(panel.feature_columns)})."
        )
    if y.shape != (n,) or origin_closes.shape != (n,):
        raise MLDataValidationError("panel.y and panel.origin_closes must align 1:1 with panel.X.")
    if np.any(origin_closes <= 0.0):
        raise MLDataValidationError("panel.origin_closes must be strictly positive.")

    for tuple_name, seq in (
        ("origin_dates", panel.origin_dates),
        ("target_dates", panel.target_dates),
        ("stock_keys", panel.stock_keys),
        ("exchanges", panel.exchanges),
    ):
        if len(seq) != n:
            raise MLDataValidationError(f"panel.{tuple_name} length ({len(seq)}) != sample_count ({n}).")

    for orig_d, targ_d in zip(panel.origin_dates, panel.target_dates):
        if (
            not isinstance(orig_d, DateType)
            or isinstance(orig_d, datetime)
            or not isinstance(targ_d, DateType)
            or isinstance(targ_d, datetime)
        ):
            raise MLDataValidationError("origin_dates and target_dates must contain datetime.date objects.")
        if not (orig_d < targ_d):
            raise MLDataValidationError(
                f"Chronological invariant violated: origin_date ({orig_d}) >= target_date ({targ_d})."
            )

    return X, y, origin_closes


def _slice_split(
    *,
    name: str,
    indices: np.ndarray,
    scaled_X: np.ndarray,
    y: np.ndarray,
    origin_closes: np.ndarray,
    origin_dates: tuple[DateType, ...],
    target_dates: tuple[DateType, ...],
    stock_keys: tuple[str, ...],
    issuer_keys: tuple[str, ...],
    exchanges: tuple[str, ...],
    weighting_strategy: str | None,
) -> SharedDatasetSplit:
    idx_list = indices.tolist()
    sub_stock_keys = tuple(stock_keys[i] for i in idx_list)
    sub_issuer_keys = tuple(issuer_keys[i] for i in idx_list)
    if weighting_strategy is not None:
        weights = compute_sample_weights(sub_stock_keys, sub_issuer_keys, strategy=weighting_strategy)
    else:
        weights = np.ones(len(idx_list), dtype=np.float64)

    return SharedDatasetSplit(
        name=name,
        X=np.ascontiguousarray(scaled_X[indices], dtype=np.float64),
        y=np.ascontiguousarray(y[indices], dtype=np.float64),
        sample_weights=weights,
        origin_closes=np.ascontiguousarray(origin_closes[indices], dtype=np.float64),
        origin_dates=tuple(origin_dates[i] for i in idx_list),
        target_dates=tuple(target_dates[i] for i in idx_list),
        stock_keys=sub_stock_keys,
        issuer_keys=sub_issuer_keys,
        exchanges=tuple(exchanges[i] for i in idx_list),
        counts_per_stock=dict(sorted(Counter(sub_stock_keys).items())),
        counts_per_issuer=dict(sorted(Counter(sub_issuer_keys).items())),
    )


def prepare_shared_dataset(
    panel: MultiStockSequencePanel,
    *,
    config: SharedDatasetConfig | None = None,
) -> PreparedSharedDataset:
    """Convert an isolated multi-stock panel into a leakage-safe shared LSTM dataset."""
    cfg = config or SharedDatasetConfig()
    raw_X, y, origin_closes = _validate_panel_for_shared_dataset(panel)
    issuer_keys, issuer_to_stocks, unknown_stocks = resolve_issuer_keys(
        panel, allow_unknown_issuers=cfg.allow_unknown_issuers
    )

    all_issuers = set(issuer_keys)
    tuning_unseen_set = set(cfg.tuning_unseen_issuers)
    final_unseen_set = set(cfg.final_unseen_issuers)

    missing_unseen = sorted((tuning_unseen_set | final_unseen_set) - all_issuers)
    if missing_unseen:
        raise MLDataValidationError(
            f"Requested unseen issuer(s) not present in sequence panel: {', '.join(missing_unseen)}."
        )

    train_issuer_set = all_issuers - tuning_unseen_set - final_unseen_set
    if not train_issuer_set:
        raise InsufficientHistoricalDataError(
            "No known training issuers remain after excluding unseen issuer groups."
        )

    is_known_issuer = np.array([iss in train_issuer_set for iss in issuer_keys], dtype=bool)
    known_dates = sorted({d for d, flag in zip(panel.target_dates, is_known_issuer) if flag})
    n_dates = len(known_dates)

    n_train_dates = int(math.floor(n_dates * float(cfg.train_ratio)))
    n_val_dates = int(math.floor(n_dates * float(cfg.validation_ratio)))
    n_test_dates = n_dates - n_train_dates - n_val_dates
    if n_train_dates < 1 or n_val_dates < 1 or n_test_dates < 1:
        raise InsufficientHistoricalDataError(
            f"Insufficient global target dates ({n_dates}) across known issuers to form non-empty "
            f"chronological train/validation/test splits."
        )

    train_end_date = known_dates[n_train_dates - 1]
    val_start_date = known_dates[n_train_dates]
    val_end_date = known_dates[n_train_dates + n_val_dates - 1]
    test_start_date = known_dates[n_train_dates + n_val_dates]
    test_end_date = known_dates[-1]

    target_date_arr = np.array(panel.target_dates, dtype=object)
    train_idx = np.flatnonzero(is_known_issuer & (target_date_arr <= train_end_date))
    val_idx = np.flatnonzero(
        is_known_issuer & (target_date_arr >= val_start_date) & (target_date_arr <= val_end_date)
    )
    test_known_idx = np.flatnonzero(is_known_issuer & (target_date_arr >= test_start_date))

    if len(train_idx) < 1 or len(val_idx) < 1 or len(test_known_idx) < 1:
        raise InsufficientHistoricalDataError(
            "Global date boundaries produced an empty train, validation, or known-issuer test split."
        )

    unseen_tuning_idx = np.array([], dtype=np.intp)
    if tuning_unseen_set:
        is_tuning_unseen = np.array([iss in tuning_unseen_set for iss in issuer_keys], dtype=bool)
        unseen_tuning_idx = np.flatnonzero(
            is_tuning_unseen & (target_date_arr >= val_start_date) & (target_date_arr <= val_end_date)
        )
        if len(unseen_tuning_idx) < 1:
            raise InsufficientHistoricalDataError(
                "Tuning unseen issuers have no target observations inside the global validation window."
            )

    unseen_final_idx = np.array([], dtype=np.intp)
    if final_unseen_set:
        is_final_unseen = np.array([iss in final_unseen_set for iss in issuer_keys], dtype=bool)
        unseen_final_idx = np.flatnonzero(is_final_unseen & (target_date_arr >= test_start_date))
        if len(unseen_final_idx) < 1:
            raise InsufficientHistoricalDataError(
                "Final unseen issuers have no target observations on or after test_start_date."
            )

    # Fit shared feature scaler strictly on training split observations only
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

    # Explicit leakage invariants across chronological and issuer boundaries
    if not (max(train_split.target_dates) < min(val_split.target_dates)):
        raise MLDataValidationError("Temporal leakage: train target dates reach validation window.")
    if not (max(val_split.target_dates) < min(test_known_split.target_dates)):
        raise MLDataValidationError("Temporal leakage: validation target dates reach test window.")
    if not set(train_split.issuer_keys).isdisjoint(tuning_unseen_set | final_unseen_set):
        raise MLDataValidationError("Issuer leakage: unseen issuer appeared in training split.")
    if unseen_final_split is not None and min(unseen_final_split.target_dates) < test_start_date:
        raise MLDataValidationError("Temporal leakage: final unseen issuer test precedes test_start_date.")

    total_known_samples = (
        train_split.sample_count + val_split.sample_count + test_known_split.sample_count
    )
    metadata = SharedDatasetMetadata(
        feature_columns=panel.feature_columns,
        sequence_length=panel.sequence_length,
        boundary_basis=_BOUNDARY_BASIS,
        scaler_method=cfg.scaler_method,
        weighting_strategy=cfg.weighting_strategy,
        total_panel_samples=panel.sample_count,
        total_known_issuer_samples=total_known_samples,
        configured_split_ratios={
            "train": float(cfg.train_ratio),
            "validation": float(cfg.validation_ratio),
            "test": float(cfg.test_ratio),
        },
        realized_known_sample_ratios={
            "train": float(train_split.sample_count / total_known_samples),
            "validation": float(val_split.sample_count / total_known_samples),
            "test": float(test_known_split.sample_count / total_known_samples),
        },
        realized_date_counts={
            "train": n_train_dates,
            "validation": n_val_dates,
            "test": n_test_dates,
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
        train_issuers=tuple(sorted(train_issuer_set)),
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
