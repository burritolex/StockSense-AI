"""Expanding-window walk-forward robustness validation for per-stock LSTM models."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date as DateType
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.ml.artifacts import load_stock_model_artifact, update_stock_artifact_evaluation_metadata
from backend.ml.config import (
    DEFAULT_WALK_FORWARD_ARTIFACT_ROOT,
    TARGET_TYPE_PCT_RETURN,
    MLDatasetConfig,
    StockIdentity,
    TrainingConfig,
)
from backend.ml.dataset import (
    PreparedStockDataset,
    prepare_stock_dataset_with_explicit_splits,
)
from backend.ml.evaluation import (
    BacktestRecord,
    compute_mae,
    compute_rmse,
    compute_safe_mape,
    evaluate_stock_lstm_model,
)
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataPreparationError,
    ModelEvaluationError,
)
from backend.ml.preprocessing import prepare_feature_dataframe, validate_ohlcv_dataframe
from backend.ml.trainer import train_stock_lstm_model


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MLConfigurationError(f"{name} must be an integer >= 1.")
    return value


@dataclass(frozen=True)
class WalkForwardConfig:
    """Configuration controlling expanding-window chronological walk-forward folds."""

    n_windows: int = 7
    window_size: int = 22
    min_train_samples: int = 150

    def __post_init__(self) -> None:
        _validate_positive_int(self.n_windows, "n_windows")
        _validate_positive_int(self.window_size, "window_size")
        _validate_positive_int(self.min_train_samples, "min_train_samples")


@dataclass(frozen=True)
class WalkForwardFoldSpec:
    """Exact chronological sample boundaries for one expanding walk-forward fold."""

    fold_index: int
    train_count: int
    validation_count: int
    test_count: int
    test_sample_start: int
    test_sample_end: int

    @property
    def total_samples(self) -> int:
        return self.train_count + self.validation_count + self.test_count


@dataclass(frozen=True)
class WalkForwardFoldResult:
    """Complete training, evaluation, and artifact verification record for one fold."""

    fold_index: int
    train_samples: int
    validation_samples: int
    test_samples: int
    train_target_start: DateType
    train_target_end: DateType
    validation_target_start: DateType
    validation_target_end: DateType
    test_target_start: DateType
    test_target_end: DateType
    scaler_fit_feature_end_date: DateType
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    lstm_rmse_inr: float
    baseline_rmse_inr: float
    lstm_mae_inr: float
    baseline_mae_inr: float
    lstm_mape_percent: float | None
    baseline_mape_percent: float | None
    lstm_return_rmse: float | None
    lstm_return_mae: float | None
    baseline_return_rmse: float | None
    baseline_return_mae: float | None
    mean_predicted_return: float
    mean_actual_return: float
    window_cumulative_return: float
    window_return_volatility: float
    rmse_improvement_pct: float
    mae_improvement_pct: float
    beat_persistence_rmse: bool
    beat_persistence_mae: bool
    artifact_dir: Path
    model_sha256: str
    reload_max_abs_pred_diff: float
    records: tuple[BacktestRecord, ...]


@dataclass(frozen=True)
class WalkForwardStockResult:
    """Aggregate walk-forward robustness outcome for one NSE/BSE equity."""

    identity: StockIdentity
    folds: tuple[WalkForwardFoldResult, ...]
    summary: dict[str, Any]


def compute_walk_forward_folds(
    total_samples: int,
    *,
    wf_config: WalkForwardConfig,
    dataset_config: MLDatasetConfig,
) -> tuple[WalkForwardFoldSpec, ...]:
    """Compute expanding-window fold sizes ending cleanly at ``total_samples``."""
    _validate_positive_int(total_samples, "total_samples")
    total_eval_samples = wf_config.n_windows * wf_config.window_size
    if total_eval_samples >= total_samples:
        raise InsufficientHistoricalDataError(
            f"Total sequences ({total_samples}) insufficient for {wf_config.n_windows} windows "
            f"of size {wf_config.window_size} ({total_eval_samples} test sequences)."
        )

    val_share = float(dataset_config.validation_ratio) / (
        float(dataset_config.train_ratio) + float(dataset_config.validation_ratio)
    )

    folds: list[WalkForwardFoldSpec] = []
    for fold_idx in range(1, wf_config.n_windows + 1):
        test_start = total_samples - (wf_config.n_windows - fold_idx + 1) * wf_config.window_size
        test_end = test_start + wf_config.window_size
        pre_window = test_start
        val_count = int(math.floor(pre_window * val_share))
        train_count = pre_window - val_count

        if train_count < wf_config.min_train_samples or val_count < 1:
            raise InsufficientHistoricalDataError(
                f"Fold {fold_idx} has insufficient pre-window history (train={train_count}, "
                f"validation={val_count}, min_train_samples={wf_config.min_train_samples})."
            )

        folds.append(
            WalkForwardFoldSpec(
                fold_index=fold_idx,
                train_count=train_count,
                validation_count=val_count,
                test_count=wf_config.window_size,
                test_sample_start=test_start,
                test_sample_end=test_end,
            )
        )

    return tuple(folds)


def prepare_walk_forward_fold_dataset(
    df: pd.DataFrame,
    *,
    symbol: str,
    exchange: str | None = None,
    dataset_config: MLDatasetConfig,
    fold: WalkForwardFoldSpec,
    precomputed_usable: pd.DataFrame | None = None,
) -> PreparedStockDataset:
    """Truncate raw OHLCV strictly at the fold's end date, recompute indicators, and split."""
    validated = validate_ohlcv_dataframe(df)
    if precomputed_usable is None:
        usable_full, _, _ = prepare_feature_dataframe(validated, config=dataset_config)
    else:
        usable_full = precomputed_usable

    cutoff_idx = fold.test_sample_end - 1 + dataset_config.sequence_length
    if cutoff_idx >= len(usable_full):
        raise MLDataPreparationError(
            f"Fold {fold.fold_index} cutoff index {cutoff_idx} exceeds usable rows ({len(usable_full)})."
        )

    cutoff_ts = pd.Timestamp(usable_full["date"].iloc[cutoff_idx])
    truncated = validated[validated["date"] <= cutoff_ts].copy()

    dataset = prepare_stock_dataset_with_explicit_splits(
        truncated,
        symbol=symbol,
        exchange=exchange,
        config=dataset_config,
        train_count=fold.train_count,
        validation_count=fold.validation_count,
        test_count=fold.test_count,
    )

    expected_start = pd.Timestamp(usable_full["date"].iloc[0]).date()
    if dataset.metadata.usable_end_date != cutoff_ts.date():
        raise MLDataPreparationError(
            f"Fold {fold.fold_index} usable_end_date {dataset.metadata.usable_end_date} "
            f"does not match fold cutoff {cutoff_ts.date()}."
        )
    if dataset.metadata.usable_start_date != expected_start:
        raise MLDataPreparationError(
            f"Fold {fold.fold_index} warm-up start date shifted ({dataset.metadata.usable_start_date} "
            f"!= {expected_start})."
        )

    return dataset


def _assert_fold_leakage_invariants(
    dataset: PreparedStockDataset,
    fold: WalkForwardFoldSpec,
    prev_test_end_date: DateType | None,
) -> None:
    meta = dataset.metadata
    if not (meta.train_target_end_date < meta.validation_target_start_date):
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: train_target_end ({meta.train_target_end_date}) "
            f"overlaps validation_target_start ({meta.validation_target_start_date})."
        )
    if not (meta.validation_target_end_date < meta.test_target_start_date):
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: validation_target_end ({meta.validation_target_end_date}) "
            f"overlaps test_target_start ({meta.test_target_start_date})."
        )
    if not (meta.scaler_fit_feature_end_date < meta.validation_target_start_date):
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: feature scaler end ({meta.scaler_fit_feature_end_date}) "
            f"reaches validation period ({meta.validation_target_start_date})."
        )
    expected_feature_samples = fold.train_count + dataset.config.sequence_length - 1
    if dataset.feature_scaler.n_samples_seen_ != expected_feature_samples:
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: feature_scaler fitted on {dataset.feature_scaler.n_samples_seen_} "
            f"samples instead of expected {expected_feature_samples}."
        )
    if meta.scaler_fit_target_end_date != meta.train_target_end_date:
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: scaler_fit_target_end_date ({meta.scaler_fit_target_end_date}) "
            f"does not match train_target_end_date ({meta.train_target_end_date})."
        )
    if (
        dataset.feature_scaler.identity.model_key != dataset.identity.model_key
        or dataset.target_scaler.identity.model_key != dataset.identity.model_key
    ):
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: scaler identities do not match dataset identity ({dataset.identity.model_key})."
        )
    if dataset.target_scaler.n_samples_seen_ != fold.train_count:
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: target_scaler fitted on {dataset.target_scaler.n_samples_seen_} "
            f"samples instead of train_count={fold.train_count}."
        )
    if prev_test_end_date is not None and not (prev_test_end_date < meta.test_target_start_date):
        raise MLDataPreparationError(
            f"Fold {fold.fold_index}: evaluation window start ({meta.test_target_start_date}) "
            f"overlaps previous fold end ({prev_test_end_date})."
        )


def _pct_improvement(baseline_val: float, lstm_val: float) -> float:
    if (
        isinstance(baseline_val, bool)
        or isinstance(lstm_val, bool)
        or not math.isfinite(baseline_val)
        or not math.isfinite(lstm_val)
    ):
        raise ModelEvaluationError(
            f"Cannot compute improvement percentage for non-finite or boolean values: "
            f"baseline={baseline_val!r}, lstm={lstm_val!r}."
        )
    if baseline_val <= 0.0:
        raise ModelEvaluationError(
            f"Cannot compute improvement percentage with non-positive baseline value {baseline_val}."
        )
    return float((baseline_val - lstm_val) / baseline_val * 100.0)


def summarize_walk_forward_folds(folds: Sequence[WalkForwardFoldResult]) -> dict[str, Any]:
    """Compute per-stock aggregate robustness, pooled error, and market-regime metrics."""
    if not folds:
        raise MLDataPreparationError("Cannot summarize an empty walk-forward fold sequence.")

    n_windows = len(folds)
    wins_rmse = sum(1 for f in folds if f.beat_persistence_rmse)
    wins_mae = sum(1 for f in folds if f.beat_persistence_mae)

    rmse_imps = np.array([f.rmse_improvement_pct for f in folds], dtype=np.float64)
    mae_imps = np.array([f.mae_improvement_pct for f in folds], dtype=np.float64)

    all_records = [rec for f in folds for rec in f.records]
    if not all_records:
        raise MLDataPreparationError("Walk-forward folds contain no evaluation records.")

    seen_target_dates: set[DateType] = set()
    duplicate_dates: list[DateType] = []
    for rec in all_records:
        if rec.target_date in seen_target_dates:
            duplicate_dates.append(rec.target_date)
        seen_target_dates.add(rec.target_date)
    if duplicate_dates:
        raise MLDataPreparationError(
            f"Duplicate target_date values detected across walk-forward folds: "
            f"{sorted(set(duplicate_dates))[:5]}"
        )

    actual_inr = np.array([r.actual_close_inr for r in all_records], dtype=np.float64)
    pred_inr = np.array([r.predicted_close_inr for r in all_records], dtype=np.float64)
    base_inr = np.array([r.baseline_close_inr for r in all_records], dtype=np.float64)

    if not np.isfinite(base_inr).all() or np.any(base_inr <= 0.0):
        raise ModelEvaluationError(
            "Walk-forward evaluation records contain non-finite or non-positive baseline_close_inr values."
        )

    pooled_lstm_rmse = compute_rmse(actual_inr, pred_inr)
    pooled_base_rmse = compute_rmse(actual_inr, base_inr)
    pooled_lstm_mae = compute_mae(actual_inr, pred_inr)
    pooled_base_mae = compute_mae(actual_inr, base_inr)
    pooled_lstm_mape = compute_safe_mape(actual_inr, pred_inr)
    pooled_base_mape = compute_safe_mape(actual_inr, base_inr)

    actual_ret = actual_inr / base_inr - 1.0
    pred_ret = pred_inr / base_inr - 1.0
    zero_ret = np.zeros_like(actual_ret)

    up_folds = [f for f in folds if f.window_cumulative_return > 0.0]
    down_or_flat_folds = [f for f in folds if f.window_cumulative_return <= 0.0]

    return {
        "n_windows": n_windows,
        "wins_rmse": wins_rmse,
        "win_pct_rmse": float(wins_rmse / n_windows * 100.0),
        "wins_mae": wins_mae,
        "win_pct_mae": float(wins_mae / n_windows * 100.0),
        "median_rmse_improvement_pct": float(np.median(rmse_imps)),
        "mean_rmse_improvement_pct": float(np.mean(rmse_imps)),
        "median_mae_improvement_pct": float(np.median(mae_imps)),
        "mean_mae_improvement_pct": float(np.mean(mae_imps)),
        "pooled_sample_count": len(all_records),
        "pooled_lstm_rmse_inr": pooled_lstm_rmse,
        "pooled_baseline_rmse_inr": pooled_base_rmse,
        "pooled_lstm_mae_inr": pooled_lstm_mae,
        "pooled_baseline_mae_inr": pooled_base_mae,
        "pooled_lstm_mape_percent": pooled_lstm_mape,
        "pooled_baseline_mape_percent": pooled_base_mape,
        "pooled_rmse_improvement_pct": _pct_improvement(pooled_base_rmse, pooled_lstm_rmse),
        "pooled_lstm_return_rmse": compute_rmse(actual_ret, pred_ret),
        "pooled_baseline_return_rmse": compute_rmse(actual_ret, zero_ret),
        "pooled_lstm_return_mae": compute_mae(actual_ret, pred_ret),
        "pooled_baseline_return_mae": compute_mae(actual_ret, zero_ret),
        "regime_breakdown": {
            "positive_return_windows": len(up_folds),
            "positive_return_wins_rmse": sum(1 for f in up_folds if f.beat_persistence_rmse),
            "non_positive_return_windows": len(down_or_flat_folds),
            "non_positive_return_wins_rmse": sum(
                1 for f in down_or_flat_folds if f.beat_persistence_rmse
            ),
        },
    }


def run_walk_forward_backtest(
    df: pd.DataFrame,
    *,
    symbol: str,
    exchange: str | None = None,
    dataset_config: MLDatasetConfig | None = None,
    training_config: TrainingConfig | None = None,
    wf_config: WalkForwardConfig | None = None,
    artifact_root: Path | None = None,
    progress_callback: Callable[[WalkForwardFoldResult], None] | None = None,
) -> WalkForwardStockResult:
    """Run expanding-window walk-forward training and persistence comparison for one stock."""
    ds_cfg = dataset_config or MLDatasetConfig(target_type=TARGET_TYPE_PCT_RETURN)
    tr_cfg = training_config or TrainingConfig(sequence_length=ds_cfg.sequence_length)
    wf_cfg = wf_config or WalkForwardConfig()
    root_dir = artifact_root if artifact_root is not None else DEFAULT_WALK_FORWARD_ARTIFACT_ROOT

    identity = StockIdentity.from_symbol(symbol, exchange=exchange)
    validated = validate_ohlcv_dataframe(df)
    usable_full, _, _ = prepare_feature_dataframe(validated, config=ds_cfg)
    total_samples = len(usable_full) - ds_cfg.sequence_length

    fold_specs = compute_walk_forward_folds(
        total_samples,
        wf_config=wf_cfg,
        dataset_config=ds_cfg,
    )

    fold_results: list[WalkForwardFoldResult] = []
    prev_spec: WalkForwardFoldSpec | None = None
    prev_test_end_date: DateType | None = None

    for fold in fold_specs:
        if prev_spec is not None and prev_spec.test_sample_end != fold.test_sample_start:
            raise MLDataPreparationError(
                f"Folds are not contiguous ({prev_spec.test_sample_end} != {fold.test_sample_start})."
            )

        ds = prepare_walk_forward_fold_dataset(
            validated,
            symbol=identity.yahoo_symbol,
            dataset_config=ds_cfg,
            fold=fold,
            precomputed_usable=usable_full,
        )
        _assert_fold_leakage_invariants(ds, fold, prev_test_end_date)

        fold_artifact_root = Path(root_dir) / f"fold_{fold.fold_index:02d}"
        fold_tr_cfg = dataclasses.replace(
            tr_cfg,
            sequence_length=ds_cfg.sequence_length,
            artifact_root=fold_artifact_root,
        )

        try:
            train_res = train_stock_lstm_model(ds, config=fold_tr_cfg)
            eval_res = evaluate_stock_lstm_model(train_res.model, ds)

            extra_wf_meta = {
                "walk_forward": {
                    "method": "expanding_window",
                    "fold_index": fold.fold_index,
                    "n_windows": wf_cfg.n_windows,
                    "window_size": wf_cfg.window_size,
                    "train_samples": fold.train_count,
                    "validation_samples": fold.validation_count,
                    "test_samples": fold.test_count,
                    "train_target_start": ds.metadata.train_target_start_date.isoformat(),
                    "train_target_end": ds.metadata.train_target_end_date.isoformat(),
                    "validation_target_start": ds.metadata.validation_target_start_date.isoformat(),
                    "validation_target_end": ds.metadata.validation_target_end_date.isoformat(),
                    "test_target_start": ds.metadata.test_target_start_date.isoformat(),
                    "test_target_end": ds.metadata.test_target_end_date.isoformat(),
                }
            }
            update_stock_artifact_evaluation_metadata(
                ds.identity,
                eval_res,
                artifact_root=fold_artifact_root,
                extra_metadata=extra_wf_meta,
            )

            loaded = load_stock_model_artifact(ds.identity, artifact_root=fold_artifact_root)
            in_mem_pred = np.asarray(
                train_res.model.predict(ds.test.X, verbose=0), dtype=np.float64
            ).reshape(-1)
            reloaded_pred = np.asarray(
                loaded.model.predict(ds.test.X, verbose=0), dtype=np.float64
            ).reshape(-1)
            reload_max_diff = float(np.max(np.abs(in_mem_pred - reloaded_pred)))
        finally:
            import keras

            keras.backend.clear_session()

        actual_ret = np.array(
            [r.actual_close_inr / r.baseline_close_inr - 1.0 for r in eval_res.records],
            dtype=np.float64,
        )
        pred_ret = np.array(
            [r.predicted_close_inr / r.baseline_close_inr - 1.0 for r in eval_res.records],
            dtype=np.float64,
        )

        lstm_rmse = float(eval_res.lstm_metrics.rmse_inr)
        base_rmse = float(eval_res.baseline_metrics.rmse_inr)
        lstm_mae = float(eval_res.lstm_metrics.mae_inr)
        base_mae = float(eval_res.baseline_metrics.mae_inr)

        fold_result = WalkForwardFoldResult(
            fold_index=fold.fold_index,
            train_samples=ds.metadata.train_samples,
            validation_samples=ds.metadata.validation_samples,
            test_samples=ds.metadata.test_samples,
            train_target_start=ds.metadata.train_target_start_date,
            train_target_end=ds.metadata.train_target_end_date,
            validation_target_start=ds.metadata.validation_target_start_date,
            validation_target_end=ds.metadata.validation_target_end_date,
            test_target_start=ds.metadata.test_target_start_date,
            test_target_end=ds.metadata.test_target_end_date,
            scaler_fit_feature_end_date=ds.metadata.scaler_fit_feature_end_date,
            epochs_trained=train_res.epochs_trained,
            best_epoch=train_res.best_epoch,
            best_val_loss=float(train_res.best_val_loss),
            lstm_rmse_inr=lstm_rmse,
            baseline_rmse_inr=base_rmse,
            lstm_mae_inr=lstm_mae,
            baseline_mae_inr=base_mae,
            lstm_mape_percent=eval_res.lstm_metrics.mape_percent,
            baseline_mape_percent=eval_res.baseline_metrics.mape_percent,
            lstm_return_rmse=(
                float(eval_res.lstm_return_metrics.rmse)
                if eval_res.lstm_return_metrics is not None
                else None
            ),
            lstm_return_mae=(
                float(eval_res.lstm_return_metrics.mae)
                if eval_res.lstm_return_metrics is not None
                else None
            ),
            baseline_return_rmse=(
                float(eval_res.baseline_return_metrics.rmse)
                if eval_res.baseline_return_metrics is not None
                else None
            ),
            baseline_return_mae=(
                float(eval_res.baseline_return_metrics.mae)
                if eval_res.baseline_return_metrics is not None
                else None
            ),
            mean_predicted_return=float(np.mean(pred_ret)),
            mean_actual_return=float(np.mean(actual_ret)),
            window_cumulative_return=float(
                eval_res.records[-1].actual_close_inr / eval_res.records[0].baseline_close_inr - 1.0
            ),
            window_return_volatility=float(np.std(actual_ret)),
            rmse_improvement_pct=_pct_improvement(base_rmse, lstm_rmse),
            mae_improvement_pct=_pct_improvement(base_mae, lstm_mae),
            beat_persistence_rmse=bool(lstm_rmse < base_rmse),
            beat_persistence_mae=bool(lstm_mae < base_mae),
            artifact_dir=loaded.artifact_dir,
            model_sha256=str(loaded.metadata["model_sha256"]),
            reload_max_abs_pred_diff=reload_max_diff,
            records=eval_res.records,
        )
        fold_results.append(fold_result)
        prev_spec = fold
        prev_test_end_date = ds.metadata.test_target_end_date

        if progress_callback is not None:
            progress_callback(fold_result)

    folds_tuple = tuple(fold_results)
    summary = summarize_walk_forward_folds(folds_tuple)
    return WalkForwardStockResult(
        identity=identity,
        folds=folds_tuple,
        summary=summary,
    )
