"""Domain exceptions for StockSense AI Phase 4 ML data preparation, training & evaluation."""

from __future__ import annotations


class MLPipelineError(Exception):
    """Root exception for all StockSense AI machine learning pipeline errors."""


class MLDataPreparationError(MLPipelineError):
    """Base exception for Phase 4 machine learning dataset preparation errors."""


class MLConfigurationError(MLDataPreparationError):
    """Raised when sequence length, split ratios, model, or training configuration is invalid."""


class MLDataValidationError(MLDataPreparationError):
    """Raised when market OHLCV or indicator data fails structural or numeric checks."""


class InsufficientHistoricalDataError(MLDataPreparationError):
    """Raised when valid observations are insufficient to build train/val/test sequences."""


class StockNotFoundForMLError(MLDataPreparationError):
    """Raised when a requested NSE/BSE equity is not present in local storage."""


class ScalerUsageError(MLDataPreparationError):
    """Raised when a scaler is used before fitting, refitted, or mismatched across stocks."""


class ModelTrainingError(MLPipelineError):
    """Raised when LSTM model training receives invalid data or fails to produce valid weights."""


class ArtifactPersistenceError(MLPipelineError):
    """Raised when saving or loading stock-isolated model artifacts fails or detects mismatch."""


class ModelNotFoundError(ArtifactPersistenceError):
    """Raised when no trained model artifact exists yet for a requested stock."""


class StaleMarketDataError(MLDataPreparationError):
    """Raised when stored historical data is older than the allowed freshness threshold."""


class PredictionError(MLPipelineError):
    """Raised when model inference or prediction post-processing fails."""


class ModelEvaluationError(MLPipelineError):
    """Raised when test-set evaluation or backtesting fails validation checks."""
