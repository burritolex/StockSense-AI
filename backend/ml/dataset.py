"""End-to-end leakage-safe dataset preparation for individual NSE/BSE LSTM models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as DateType
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.data.repository import get_historical_prices, get_stock
from backend.ml.config import (
    TARGET_FORMULAS,
    TARGET_RECONSTRUCTION_FORMULAS,
    TARGET_TYPE_CLOSE,
    TARGET_TYPE_PCT_RETURN,
    MLDatasetConfig,
    StockIdentity,
)
from backend.ml.exceptions import InsufficientHistoricalDataError, StockNotFoundForMLError
from backend.ml.preprocessing import (
    StockMinMaxScaler,
    compute_next_day_pct_returns,
    prepare_feature_dataframe,
)
from backend.ml.sequences import generate_time_series_sequences


@dataclass(frozen=True)
class DatasetSplit:
    """Single chronological partition (train, validation, or test) of LSTM sequences."""

    name: str
    X: np.ndarray
    y: np.ndarray
    origin_dates: tuple[DateType, ...]
    target_dates: tuple[DateType, ...]

    @property
    def sample_count(self) -> int:
        return int(self.y.shape[0])


@dataclass(frozen=True)
class DatasetMetadata:
    """Reproducible metadata describing stock identity, splits, and preprocessing bounds."""

    identity: StockIdentity
    sequence_length: int
    feature_columns: tuple[str, ...]
    target_column: str
    raw_row_count: int
    warmup_rows_dropped: int
    usable_row_count: int
    total_samples: int
    train_samples: int
    validation_samples: int
    test_samples: int
    usable_start_date: DateType
    usable_end_date: DateType
    scaler_fit_feature_end_date: DateType
    scaler_fit_target_start_date: DateType
    scaler_fit_target_end_date: DateType
    train_target_start_date: DateType
    train_target_end_date: DateType
    validation_target_start_date: DateType
    validation_target_end_date: DateType
    test_target_start_date: DateType
    test_target_end_date: DateType
    target_type: str = TARGET_TYPE_CLOSE

    def to_dict(self) -> dict[str, Any]:
        """Serialize dataset metadata for future training tracking/versioning."""
        return {
            "model_key": self.identity.model_key,
            "exchange": self.identity.exchange,
            "symbol": self.identity.symbol,
            "yahoo_symbol": self.identity.yahoo_symbol,
            "sequence_length": self.sequence_length,
            "feature_columns": list(self.feature_columns),
            "target_column": self.target_column,
            "target_type": self.target_type,
            "target_formula": TARGET_FORMULAS[self.target_type],
            "reconstruction_formula": TARGET_RECONSTRUCTION_FORMULAS[self.target_type],
            "raw_row_count": self.raw_row_count,
            "warmup_rows_dropped": self.warmup_rows_dropped,
            "usable_row_count": self.usable_row_count,
            "total_samples": self.total_samples,
            "train_samples": self.train_samples,
            "validation_samples": self.validation_samples,
            "test_samples": self.test_samples,
            "usable_start_date": self.usable_start_date.isoformat(),
            "usable_end_date": self.usable_end_date.isoformat(),
            "scaler_fit_feature_end_date": self.scaler_fit_feature_end_date.isoformat(),
            "scaler_fit_target_start_date": self.scaler_fit_target_start_date.isoformat(),
            "scaler_fit_target_end_date": self.scaler_fit_target_end_date.isoformat(),
            "train_target_start_date": self.train_target_start_date.isoformat(),
            "train_target_end_date": self.train_target_end_date.isoformat(),
            "validation_target_start_date": self.validation_target_start_date.isoformat(),
            "validation_target_end_date": self.validation_target_end_date.isoformat(),
            "test_target_start_date": self.test_target_start_date.isoformat(),
            "test_target_end_date": self.test_target_end_date.isoformat(),
        }


@dataclass(frozen=True)
class PreparedStockDataset:
    """Complete Phase 4.1 output bundle ready for downstream Phase 4.2 LSTM training."""

    identity: StockIdentity
    config: MLDatasetConfig
    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit
    feature_scaler: StockMinMaxScaler
    target_scaler: StockMinMaxScaler
    metadata: DatasetMetadata


def compute_chronological_split_sizes(
    total_samples: int,
    config: MLDatasetConfig,
) -> tuple[int, int, int]:
    """Compute non-empty chronological sample counts for train, validation, and test."""
    train_count = int(total_samples * config.train_ratio)
    val_count = int(total_samples * config.validation_ratio)
    test_count = total_samples - train_count - val_count
    if train_count < 1 or val_count < 1 or test_count < 1:
        raise InsufficientHistoricalDataError(
            f"Insufficient total sequences ({total_samples}) to produce non-empty train/validation/test splits "
            f"with ratios ({config.train_ratio:.2f}/{config.validation_ratio:.2f}/{config.test_ratio:.2f}) "
            f"for sequence_length={config.sequence_length}."
        )
    return train_count, val_count, test_count


def _assemble_prepared_dataset(
    usable_df: pd.DataFrame,
    *,
    identity: StockIdentity,
    cfg: MLDatasetConfig,
    raw_row_count: int,
    warmup_dropped: int,
    train_count: int,
    val_count: int,
    test_count: int,
) -> PreparedStockDataset:
    """Build leakage-safe scaled sequence splits from a post-warmup feature DataFrame."""
    usable_rows = len(usable_df)
    total_samples = usable_rows - cfg.sequence_length
    if (
        any(
            isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1
            for cnt in (train_count, val_count, test_count)
        )
        or total_samples != train_count + val_count + test_count
    ):
        raise InsufficientHistoricalDataError(
            f"Explicit split counts ({train_count}/{val_count}/{test_count}) must be positive integers "
            f"summing to post-warmup sequences ({total_samples}) for '{identity.yahoo_symbol}'."
        )

    dates = tuple(pd.Timestamp(d).date() for d in usable_df["date"])
    raw_features = usable_df[list(cfg.feature_columns)].to_numpy(dtype=np.float64)
    raw_close = usable_df[cfg.target_column].to_numpy(dtype=np.float64)
    if cfg.target_type == TARGET_TYPE_PCT_RETURN:
        raw_targets = compute_next_day_pct_returns(raw_close)
        target_feature_names: tuple[str, ...] = (TARGET_TYPE_PCT_RETURN,)
    else:
        raw_targets = raw_close
        target_feature_names = (cfg.target_column,)

    # Leakage-safe fitting boundaries:
    # - Training sequence k (0 <= k < train_count) reads features[k : k + L] and targets[k + L].
    # - Feature scaler fits ONLY rows 0 .. (train_count + L - 2), i.e. exclusively X_train feature rows.
    # - Target scaler fits ONLY rows L .. (train_count + L - 1), i.e. exclusively y_train targets.
    feature_fit_end = train_count + cfg.sequence_length - 1
    target_fit_start = cfg.sequence_length
    target_fit_end = train_count + cfg.sequence_length

    feature_scaler = StockMinMaxScaler(
        identity=identity,
        role="feature",
        feature_names=cfg.feature_columns,
        feature_range=cfg.feature_range,
    )
    target_scaler = StockMinMaxScaler(
        identity=identity,
        role="target",
        feature_names=target_feature_names,
        feature_range=cfg.feature_range,
    )

    feature_scaler.fit(raw_features[:feature_fit_end], identity=identity)
    target_scaler.fit(
        raw_targets[target_fit_start:target_fit_end].reshape(-1, 1),
        identity=identity,
    )

    scaled_features = feature_scaler.transform(raw_features, identity=identity)
    scaled_targets = target_scaler.transform(raw_targets.reshape(-1, 1), identity=identity).ravel()

    bundle = generate_time_series_sequences(
        scaled_features,
        scaled_targets,
        dates,
        sequence_length=cfg.sequence_length,
    )

    val_end_idx = train_count + val_count
    train_split = DatasetSplit(
        name="train",
        X=bundle.X[:train_count],
        y=bundle.y[:train_count],
        origin_dates=bundle.origin_dates[:train_count],
        target_dates=bundle.target_dates[:train_count],
    )
    val_split = DatasetSplit(
        name="validation",
        X=bundle.X[train_count:val_end_idx],
        y=bundle.y[train_count:val_end_idx],
        origin_dates=bundle.origin_dates[train_count:val_end_idx],
        target_dates=bundle.target_dates[train_count:val_end_idx],
    )
    test_split = DatasetSplit(
        name="test",
        X=bundle.X[val_end_idx:],
        y=bundle.y[val_end_idx:],
        origin_dates=bundle.origin_dates[val_end_idx:],
        target_dates=bundle.target_dates[val_end_idx:],
    )

    metadata = DatasetMetadata(
        identity=identity,
        sequence_length=cfg.sequence_length,
        feature_columns=cfg.feature_columns,
        target_column=cfg.target_column,
        raw_row_count=raw_row_count,
        warmup_rows_dropped=warmup_dropped,
        usable_row_count=usable_rows,
        total_samples=total_samples,
        train_samples=train_count,
        validation_samples=val_count,
        test_samples=test_count,
        usable_start_date=dates[0],
        usable_end_date=dates[-1],
        scaler_fit_feature_end_date=dates[feature_fit_end - 1],
        scaler_fit_target_start_date=dates[target_fit_start],
        scaler_fit_target_end_date=dates[target_fit_end - 1],
        train_target_start_date=train_split.target_dates[0],
        train_target_end_date=train_split.target_dates[-1],
        validation_target_start_date=val_split.target_dates[0],
        validation_target_end_date=val_split.target_dates[-1],
        test_target_start_date=test_split.target_dates[0],
        test_target_end_date=test_split.target_dates[-1],
        target_type=cfg.target_type,
    )

    return PreparedStockDataset(
        identity=identity,
        config=cfg,
        train=train_split,
        validation=val_split,
        test=test_split,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        metadata=metadata,
    )


def prepare_stock_dataset_with_explicit_splits(
    df: pd.DataFrame,
    *,
    symbol: str,
    exchange: str | None = None,
    config: MLDatasetConfig | None = None,
    train_count: int,
    validation_count: int,
    test_count: int,
) -> PreparedStockDataset:
    """Prepare leakage-safe datasets using caller-provided chronological split sample counts."""
    identity = StockIdentity.from_symbol(symbol, exchange=exchange)
    cfg = config or MLDatasetConfig()
    usable_df, raw_row_count, warmup_dropped = prepare_feature_dataframe(df, config=cfg)
    return _assemble_prepared_dataset(
        usable_df,
        identity=identity,
        cfg=cfg,
        raw_row_count=raw_row_count,
        warmup_dropped=warmup_dropped,
        train_count=train_count,
        val_count=validation_count,
        test_count=test_count,
    )


def prepare_stock_dataset_from_dataframe(
    df: pd.DataFrame,
    *,
    symbol: str,
    exchange: str | None = None,
    config: MLDatasetConfig | None = None,
) -> PreparedStockDataset:
    """Prepare leakage-safe normalized LSTM datasets from an OHLCV DataFrame for one stock."""
    identity = StockIdentity.from_symbol(symbol, exchange=exchange)
    cfg = config or MLDatasetConfig()

    usable_df, raw_row_count, warmup_dropped = prepare_feature_dataframe(df, config=cfg)
    usable_rows = len(usable_df)
    total_samples = usable_rows - cfg.sequence_length
    if total_samples < 3:
        raise InsufficientHistoricalDataError(
            f"Stock '{identity.yahoo_symbol}' has {usable_rows} post-warmup trading day(s), "
            f"insufficient for sequence_length={cfg.sequence_length} and 3-way chronological splitting "
            f"(minimum required post-warmup rows: {cfg.sequence_length + 3})."
        )

    train_count, val_count, test_count = compute_chronological_split_sizes(total_samples, cfg)
    return _assemble_prepared_dataset(
        usable_df,
        identity=identity,
        cfg=cfg,
        raw_row_count=raw_row_count,
        warmup_dropped=warmup_dropped,
        train_count=train_count,
        val_count=val_count,
        test_count=test_count,
    )


def load_stock_ohlcv_dataframe(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    start_date: DateType | None = None,
    end_date: DateType | None = None,
) -> tuple[StockIdentity, pd.DataFrame]:
    """Load stored SQLite OHLCV candles for one Indian equity as a raw DataFrame."""
    identity = StockIdentity.from_symbol(symbol, exchange=exchange)
    stock = get_stock(db, identity.yahoo_symbol)
    if stock is None:
        raise StockNotFoundForMLError(
            f"Stock '{identity.yahoo_symbol}' is not stored in the database. Fetch historical prices first."
        )

    rows = get_historical_prices(db, stock.id, start_date=start_date, end_date=end_date)
    if not rows:
        raise InsufficientHistoricalDataError(
            f"Stock '{identity.yahoo_symbol}' has no stored historical price records in the requested range."
        )

    df = pd.DataFrame(
        [
            {
                "date": row.date,
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": int(row.volume),
            }
            for row in rows
        ]
    )
    return identity, df


def prepare_stock_dataset_from_db(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    config: MLDatasetConfig | None = None,
    start_date: DateType | None = None,
    end_date: DateType | None = None,
) -> PreparedStockDataset:
    """Load stored SQLite OHLCV candles for one Indian equity and build its LSTM datasets.

    Never makes external Yahoo Finance requests.
    """
    identity, df = load_stock_ohlcv_dataframe(
        db,
        symbol=symbol,
        exchange=exchange,
        start_date=start_date,
        end_date=end_date,
    )
    return prepare_stock_dataset_from_dataframe(
        df,
        symbol=identity.yahoo_symbol,
        config=config,
    )
