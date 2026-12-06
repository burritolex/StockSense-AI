# StockSense AI — Machine Learning Module (Future Phases)

This directory is reserved for **Phase 2+** machine learning and quantitative pipeline components.

> **Phase 1 Status:** No market data fetching, technical indicators, model training, evaluation, or forecasting code is implemented here yet.

## Planned Capabilities (Future Phases)

1. **Market Data Ingestion**
   - Historical OHLCV data collection via `yfinance` (Yahoo Finance API) and optional Kaggle Stock Data loaders.
2. **Feature Engineering & Technical Indicators**
   - Moving Averages (SMA, EMA), Relative Strength Index (RSI), MACD, and volatility metrics using `pandas` and `numpy`.
3. **Preprocessing & Sequence Generation**
   - Normalization (`scikit-learn` scalers) and sliding-window time-series sequence generation without data leakage.
4. **Deep Learning Forecasting**
   - LSTM and GRU neural networks built with `tensorflow` / `keras`.
5. **Evaluation & Backtesting**
   - Root Mean Squared Error (RMSE) evaluation, historical backtesting, and actual-vs-predicted visualization (`matplotlib`).

## Planned Dependencies

- `pandas`
- `numpy`
- `tensorflow`
- `scikit-learn`
- `matplotlib`
- `yfinance`
