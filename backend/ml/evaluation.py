"""Untouched test-set INR evaluation metrics and chronological backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as DateType
from typing import Any

import numpy as np

from backend.ml.config import TARGET_TYPE_CLOSE, TARGET_TYPE_PCT_RETURN, StockIdentity
from backend.ml.dataset import PreparedStockDataset
from backend.ml.exceptions import MLDataValidationError, ModelEvaluationError
from backend.ml.preprocessing import reconstruct_close_from_pct_return


@dataclass(frozen=True)
class EvaluationMetrics:
    """Forecast error metrics reported in INR (and percentage MAPE when mathematically safe)."""

    rmse_inr: float
    mae_inr: float
    mape_percent: float | None
    sample_count: int


@dataclass(frozen=True)
class ReturnEvaluationMetrics:
    """Supplementary error metrics in simple percentage return space."""

    rmse: float
    mae: float
    sample_count: int


@dataclass(frozen=True)
class BacktestRecord:
    """Single chronological test prediction aligned to its origin and target trading dates."""

    origin_date: DateType
    target_date: DateType
    actual_close_inr: float
    predicted_close_inr: float
    baseline_close_inr: float
    prediction_error_inr: float
    baseline_error_inr: float


@dataclass(frozen=True)
class BacktestEvaluationResult:
    """Structured test-set evaluation and persistence-baseline comparison in INR."""

    identity: StockIdentity
    sequence_length: int
    lstm_metrics: EvaluationMetrics
    baseline_metrics: EvaluationMetrics
    rmse_improvement_vs_baseline_inr: float
    mae_improvement_vs_baseline_inr: float
    records: tuple[BacktestRecord, ...]
    target_type: str = TARGET_TYPE_CLOSE
    lstm_return_metrics: ReturnEvaluationMetrics | None = None
    baseline_return_metrics: ReturnEvaluationMetrics | None = None


def _validate_eval_arrays(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    for name, raw in (("actual", actual), ("predicted", predicted)):
        raw_arr = np.asarray(raw)
        if raw_arr.dtype == np.bool_ or (
            raw_arr.dtype == object
            and any(isinstance(v, (bool, np.bool_)) for v in raw_arr.flat)
        ):
            raise ModelEvaluationError(
                f"{name} evaluation array cannot contain boolean values."
            )
    act = np.asarray(actual, dtype=np.float64).reshape(-1)
    pred = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if act.size == 0 or act.shape != pred.shape:
        raise ModelEvaluationError(
            "actual and predicted arrays must be non-empty and have matching shapes."
        )
    if not np.isfinite(act).all() or not np.isfinite(pred).all():
        raise ModelEvaluationError("Evaluation arrays cannot contain NaN or infinite values.")
    return act, pred


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE) in original units."""
    act, pred = _validate_eval_arrays(actual, predicted)
    return float(np.sqrt(np.mean(np.square(act - pred))))


def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE) in original units."""
    act, pred = _validate_eval_arrays(actual, predicted)
    return float(np.mean(np.abs(act - pred)))


def compute_safe_mape(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    zero_threshold: float = 1e-8,
) -> float | None:
    """Compute MAPE (%) safely, returning None when any actual value is zero or near-zero."""
    act, pred = _validate_eval_arrays(actual, predicted)
    if np.any(np.abs(act) <= zero_threshold):
        return None
    return float(np.mean(np.abs((act - pred) / act)) * 100.0)


def evaluate_stock_lstm_model(
    model: Any,
    dataset: PreparedStockDataset,
) -> BacktestEvaluationResult:
    """Evaluate a trained per-stock LSTM model on the untouched test split in INR.

    Compares predictions against a causal persistence baseline (last observed closing
    price inside each test input sequence) in strict chronological order.
    """
    if not isinstance(dataset, PreparedStockDataset):
        raise ModelEvaluationError("dataset must be a PreparedStockDataset instance.")
    if model is None:
        raise ModelEvaluationError("model cannot be None.")

    test_split = dataset.test
    if test_split.sample_count < 1:
        raise ModelEvaluationError("dataset.test cannot be empty during evaluation.")
    if not np.isfinite(test_split.X).all() or not np.isfinite(test_split.y).all():
        raise ModelEvaluationError("dataset.test contains NaN or infinite values.")

    if (
        dataset.feature_scaler.identity.model_key != dataset.identity.model_key
        or dataset.target_scaler.identity.model_key != dataset.identity.model_key
    ):
        raise ModelEvaluationError("Dataset scaler identities do not match dataset.identity.")

    try:
        close_col_idx = dataset.config.feature_columns.index(dataset.config.target_column)
    except ValueError as exc:
        raise ModelEvaluationError(
            f"Target column '{dataset.config.target_column}' was not found in feature_columns."
        ) from exc

    raw_model_output = model.predict(test_split.X, verbose=0)
    scaled_preds = np.asarray(raw_model_output, dtype=np.float64).reshape(-1)
    if scaled_preds.shape != test_split.y.shape or not np.isfinite(scaled_preds).all():
        raise ModelEvaluationError(
            f"Model prediction output shape {scaled_preds.shape} is invalid or non-finite."
        )

    # Causal persistence baseline: predict next close = last observed close in X_test[:, -1, :]
    last_step_features_inr = dataset.feature_scaler.inverse_transform(
        test_split.X[:, -1, :],
        identity=dataset.identity,
    )
    baseline_inr = np.asarray(last_step_features_inr[:, close_col_idx], dtype=np.float64)

    lstm_return_metrics: ReturnEvaluationMetrics | None = None
    baseline_return_metrics: ReturnEvaluationMetrics | None = None

    if dataset.config.target_type == TARGET_TYPE_PCT_RETURN:
        actual_returns = dataset.target_scaler.inverse_transform(
            test_split.y, identity=dataset.identity
        )
        predicted_returns = dataset.target_scaler.inverse_transform(
            scaled_preds, identity=dataset.identity
        )
        try:
            actual_inr = reconstruct_close_from_pct_return(baseline_inr, actual_returns)
            predicted_inr = reconstruct_close_from_pct_return(baseline_inr, predicted_returns)
        except MLDataValidationError as exc:
            raise ModelEvaluationError(
                f"Failed to reconstruct INR closing prices from percentage returns: {exc}"
            ) from exc

        zero_returns = np.zeros_like(actual_returns, dtype=np.float64)
        lstm_return_metrics = ReturnEvaluationMetrics(
            rmse=compute_rmse(actual_returns, predicted_returns),
            mae=compute_mae(actual_returns, predicted_returns),
            sample_count=test_split.sample_count,
        )
        baseline_return_metrics = ReturnEvaluationMetrics(
            rmse=compute_rmse(actual_returns, zero_returns),
            mae=compute_mae(actual_returns, zero_returns),
            sample_count=test_split.sample_count,
        )
    else:
        actual_inr = dataset.target_scaler.inverse_transform(
            test_split.y, identity=dataset.identity
        )
        predicted_inr = dataset.target_scaler.inverse_transform(
            scaled_preds, identity=dataset.identity
        )

    lstm_metrics = EvaluationMetrics(
        rmse_inr=compute_rmse(actual_inr, predicted_inr),
        mae_inr=compute_mae(actual_inr, predicted_inr),
        mape_percent=compute_safe_mape(actual_inr, predicted_inr),
        sample_count=test_split.sample_count,
    )
    baseline_metrics = EvaluationMetrics(
        rmse_inr=compute_rmse(actual_inr, baseline_inr),
        mae_inr=compute_mae(actual_inr, baseline_inr),
        mape_percent=compute_safe_mape(actual_inr, baseline_inr),
        sample_count=test_split.sample_count,
    )

    records = tuple(
        BacktestRecord(
            origin_date=test_split.origin_dates[i],
            target_date=test_split.target_dates[i],
            actual_close_inr=float(actual_inr[i]),
            predicted_close_inr=float(predicted_inr[i]),
            baseline_close_inr=float(baseline_inr[i]),
            prediction_error_inr=float(predicted_inr[i] - actual_inr[i]),
            baseline_error_inr=float(baseline_inr[i] - actual_inr[i]),
        )
        for i in range(test_split.sample_count)
    )

    return BacktestEvaluationResult(
        identity=dataset.identity,
        sequence_length=dataset.config.sequence_length,
        lstm_metrics=lstm_metrics,
        baseline_metrics=baseline_metrics,
        rmse_improvement_vs_baseline_inr=baseline_metrics.rmse_inr - lstm_metrics.rmse_inr,
        mae_improvement_vs_baseline_inr=baseline_metrics.mae_inr - lstm_metrics.mae_inr,
        records=records,
        target_type=dataset.config.target_type,
        lstm_return_metrics=lstm_return_metrics,
        baseline_return_metrics=baseline_return_metrics,
    )
