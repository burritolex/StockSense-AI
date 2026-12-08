# StockSense AI

**Phase 1, Phase 2, Phase 3 & Phase 4 (4.1–4.3) — Foundation, Data, Indicators, LSTM & Predictions**

StockSense AI is an intelligent stock price forecasting platform being developed across structured engineering phases. Phase 1 establishes the application foundation, modular backend/frontend separation, SQLite/SQLAlchemy persistence with Alembic migrations, and a security-first authentication system. Phase 2 adds Indian equity (NSE/BSE) historical data collection, SQLite market data persistence, and FastAPI `/market/*` endpoints. Phase 3 adds causal Pandas technical indicators (SMA, EMA, RSI, MACD) computed dynamically from stored historical prices. Phase 4.1 adds a leakage-safe ML data-preparation pipeline (`backend/ml/`), Phase 4.2 adds per-stock TensorFlow/Keras LSTM training and evaluation, and Phase 4.3 adds FastAPI prediction endpoints (`/predictions/*`) plus interactive Streamlit dashboard forecasting.

> **Scope Note:** StockSense AI supports **Indian equities only** (NSE `.NS` and BSE `.BO`, `INR` currency). Machine learning predictions are experimental estimates derived from historical data and never guarantee future prices or profitable trading.

---

## Technology Stack

- **Language:** Python (3.11+ targeted; verified locally on Python 3.12)
- **Backend API:** FastAPI + Uvicorn + Pydantic v2
- **Frontend UI:** Streamlit
- **Database & ORM:** SQLite + SQLAlchemy 2.0 + Alembic
- **Security & Auth:** Argon2id (`argon2-cffi`), HMAC-SHA256 keyed token hashing, server-side sessions, HttpOnly/SameSite cookies, session-bound CSRF tokens, sliding-window rate limiting
- **Email Delivery:** Python `smtplib` with TLS (`STARTTLS` / `SMTP_SSL`) and HTML templates
- **Market Data (Phase 2.1):** Pandas + `yfinance` (Indian equities on NSE/BSE)
- **Testing:** Pytest + FastAPI `TestClient` (`httpx`)
- **Planned Future ML Stack (Phase 2.2+):** NumPy, TensorFlow/Keras, Scikit-learn, Matplotlib

---

## Project Structure

```text
StockSense-AI/
├── .streamlit/
│   └── config.toml             # Dark fintech Streamlit theme & custom nav router setting
├── backend/
│   ├── main.py                 # FastAPI app, CORS, security headers, /health, lifespan migrations
│   ├── config.py               # Pydantic settings & production secret validation
│   ├── rate_limit.py           # Thread-safe sliding-window rate limiter
│   ├── auth/
│   │   ├── routes.py           # /auth/* endpoints
│   │   ├── schemas.py          # Request/response validation & password strength rules
│   │   ├── service.py          # Registration, login, verification, reset, profile logic
│   │   └── dependencies.py     # Session cookie & CSRF verification dependencies
│   ├── security/
│   │   ├── hashing.py          # Argon2id password hashing & verification
│   │   ├── sessions.py         # Server-side session lifecycle & revocation
│   │   └── tokens.py           # CSPRNG token generation & HMAC-SHA256 hashing
│   ├── email/
│   │   ├── smtp_service.py     # TLS SMTP delivery & error handling
│   │   └── templates.py        # HTML & plain-text email templates
│   ├── data/
│   │   ├── __init__.py
│   │   ├── exceptions.py       # Domain exceptions for data collection & validation
│   │   ├── repository.py       # SQLAlchemy CRUD & upsert persistence for Stock/HistoricalPrice
│   │   ├── symbols.py          # Indian equity normalization (NSE .NS / BSE .BO only)
│   │   ├── validation.py       # MultiIndex flattening, OHLC envelope, deduping & sorting
│   │   └── yahoo_service.py    # Daily historical OHLCV fetcher via yfinance
│   ├── indicators/
│   │   ├── __init__.py
│   │   └── technical.py        # Causal SMA, EMA, Wilder RSI & MACD calculations (Phase 3)
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── artifacts.py        # Isolated per-stock Keras model & metadata persistence
│   │   ├── config.py           # StockIdentity, 90/60-day lookbacks, splits & LSTM/training configs
│   │   ├── dataset.py          # Leakage-safe DB/DataFrame preparation & 70/15/15 splits
│   │   ├── evaluation.py       # Untouched test-set INR metrics & persistence baseline backtest
│   │   ├── exceptions.py       # ML validation, training, artifact & evaluation exceptions
│   │   ├── model.py            # Reproducible TensorFlow/Keras LSTM regressor builder
│   │   ├── predictor.py        # Prediction workflow, availability checks & freshness guard (Phase 4.3)
│   │   ├── preprocessing.py    # OHLCV/indicator checks & stock-bound MinMax scalers
│   │   ├── sequences.py        # Chronological sliding-window sequence generation
│   │   └── trainer.py          # Validation-controlled LSTM training orchestration
│   ├── predictions/
│   │   ├── __init__.py
│   │   ├── routes.py           # Authenticated /predictions endpoints (Phase 4.3)
│   │   └── schemas.py          # Pydantic request/response schemas for INR forecasts
│   └── market/
│       ├── __init__.py
│       ├── routes.py           # Protected /market/* endpoints
│       ├── schemas.py          # Market request & response schemas
│       └── service.py          # Cache-aware fetch/store, retrieval & indicator orchestration
├── database/
│   ├── database.py             # SQLite engine (PRAGMA foreign_keys=ON), SessionLocal, Alembic runner
│   ├── models.py               # User/Session/Token + Stock/HistoricalPrice ORM models
│   └── migrations/             # Alembic environment & revisions (0001_initial_auth, 0002_add_market_data)
├── frontend/
│   ├── app.py                  # Central Streamlit router & query-param token scrubber
│   ├── api_client.py           # Server-side httpx.Client stored in st.session_state
│   ├── styles.py               # Dark navy fintech CSS styling
│   ├── components/
│   │   └── sidebar.py          # Authenticated & unauthenticated navigation sidebar
│   └── pages/
│       ├── login.py
│       ├── register.py
│       ├── verify_email.py
│       ├── forgot_password.py
│       ├── reset_password.py
│       ├── dashboard.py        # Authenticated NSE/BSE LSTM forecasting dashboard (Phase 4.3)
│       └── profile.py          # Minimal identity view, password change, account deletion
├── ml/
│   └── README.md               # Future Phase 2+ ML architecture roadmap
├── tests/
│   ├── conftest.py             # Isolated test SQLite DB & mocked SMTP fixtures
│   ├── test_auth.py            # End-to-end auth, session, CSRF, rate-limit, reset tests
│   ├── test_database.py        # Migration schema, unique constraints & cascade deletion tests
│   ├── test_indicators.py      # Phase 3 SMA/EMA/RSI/MACD math, edge-case & look-ahead tests
│   ├── test_indicators_api.py  # Phase 3 GET /market/stocks/{symbol}/indicators API tests
│   ├── test_market_data.py     # Offline Phase 2.1 symbol, OHLC validation & yfinance tests
│   ├── test_market_repository.py # Phase 2.2 SQLite persistence, upsert & migration 0002 tests
│   ├── test_market_api.py      # Phase 2.2 FastAPI /market/* endpoint & integration tests
│   ├── test_ml_data_preparation.py # Phase 4.1 leakage-safe scaling, splits & isolation tests
│   ├── test_ml_lstm_training.py # Phase 4.2 LSTM training, artifacts, isolation & backtest tests
│   └── test_predictions_api.py # Phase 4.3 prediction workflow, freshness & /predictions API tests
├── .env.example
├── .gitignore
├── alembic.ini
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Installation & Virtual Environment Setup

1. **Clone or enter the repository:**
   ```powershell
   cd StockSense-AI
   ```

2. **Create and activate a virtual environment:**

   Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Environment Configuration

Copy `.env.example` to `.env` and populate secrets before running the application:

```powershell
Copy-Item .env.example .env
```

Generate a strong `SECRET_KEY` (at least 32 characters; enforced strictly when `APP_ENV=production`):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Key environment variables in `.env`:

- `APP_ENV`: `development`, `testing`, or `production`
- `SECRET_KEY`: Secret key used for HMAC-SHA256 token hashing
- `DATABASE_URL`: SQLAlchemy database URL (default: `sqlite:///./stocksense.db`)
- `FRONTEND_URL`: Allowed CORS origin and base URL for email links (default: `http://localhost:8501`)
- `BACKEND_URL`: FastAPI base URL used by Streamlit (default: `http://localhost:8000`)

---

## SMTP Email Configuration

Email verification and password recovery require an SMTP server. Configure these variables in `.env`:

```env
SMTP_HOST=smtp.example.com
SMTP_PORT=587
SMTP_USERNAME=your-smtp-username
SMTP_PASSWORD=your-smtp-password
SMTP_FROM_EMAIL=no-reply@example.com
```

- Port `465` uses implicit `SMTP_SSL` with TLS verification.
- Port `587` (and other ports) upgrades the connection via `STARTTLS`.
- If SMTP is unconfigured or delivery fails, the API returns `503 Service Unavailable` and rolls back pending registration/token changes rather than faking success or bypassing verification.
- For **local development inspection only**, setting `DEV_LOG_EMAIL_LINKS=true` while `APP_ENV=development` writes generated links to `logs/dev_email_links.log` (gitignored and automatically disabled in `production`). Real SMTP delivery is still required unless tested against a local SMTP sink (such as Mailpit) or mocked in automated tests.

---

## Running the Application

Start the **FastAPI backend** and **Streamlit frontend** in two separate terminals (with `.venv` activated):

### 1. Start FastAPI Backend

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- Health check: `GET http://localhost:8000/health`
- Interactive OpenAPI docs: `http://localhost:8000/docs`

### 2. Start Streamlit Frontend

```bash
streamlit run frontend/app.py --server.port 8501
```

- UI URL: `http://localhost:8501`

---

## Running Automated Tests

Automated tests use an isolated temporary SQLite database and mock SMTP delivery (no real emails are ever sent).

```bash
pytest
```

---

## Security Architecture & Known Framework Limitations

### Implemented Controls
- **Minimal Data Collection:** Stores only `email`, Argon2id `password_hash`, `is_verified`, and UTC `created_at`.
- **Argon2id Password Hashing:** Configured with `time_cost=3`, `memory_cost=65536` (64 MiB), `parallelism=4`.
- **No Plaintext Tokens:** Session tokens, CSRF tokens, email verification tokens, and password reset tokens are generated with `secrets.token_urlsafe(32)` and stored exclusively as HMAC-SHA256 digests.
- **Server-Side Sessions & Revocation:** Sessions carry expiration (`expires_at`) and explicit revocation (`revoked_at`), invalidated on logout, password reset, password change (rotates the active session and CSRF token while revoking all prior sessions), and account deletion.
- **Rate Limiting:** Sliding-window throttling on login attempts, verification email resends, and forgot-password requests with automatic expired-bucket eviction.
- **CORS & Security Headers:** Restricted to `FRONTEND_URL` with `nosniff`, `DENY`, `no-referrer`, and `Cache-Control: no-store` on `/auth/*`.

### Streamlit–FastAPI Boundary Limitations (Documented)
1. **Server-to-Server Cookie Storage:** Streamlit executes Python code on the Streamlit server and communicates with FastAPI via an `httpx.Client` kept in server-side `st.session_state`. Authentication tokens are **never** stored in browser `localStorage` or session query strings, though the browser communicates with Streamlit over Streamlit's own WebSocket/session mechanism rather than directly receiving the FastAPI `HttpOnly` cookie.
2. **Loopback Rate Limiting Behind Streamlit:** Because Streamlit forwards requests from loopback (`127.0.0.1` / `::1`) without trusting client-supplied `X-Forwarded-For` headers, applying a shared IP rate limit to loopback traffic would allow one user's failed attempts to lock out all other Streamlit users. To avoid cross-user lockouts, IP-based throttling is skipped for loopback addresses while per-account rate limiting remains active on every request, and non-loopback IP throttling remains active for direct external clients. Public multi-user deployments behind Streamlit should place a trusted reverse proxy or WAF in front of Streamlit for per-client-IP rate limiting.
3. **In-Memory Rate Limiter:** The Phase 1 sliding-window rate limiter stores counters in process memory (with automatic expired/empty bucket cleanup); multi-worker production deployments should replace `backend/rate_limit.py` with a shared Redis-backed store.
4. **Email Link Query Parameters:** Standard email verification and password reset links pass a single-use, short-lived verification/reset token (never a session token) via URL query parameters to Streamlit, which immediately consumes and clears the query parameter via `st.query_params.clear()`.

---

## Indian Market Historical Data Collection & Persistence (Phase 2.1 & 2.2)

The `backend/data/` and `backend/market/` packages provide historical market data collection, SQLite persistence, and authenticated FastAPI endpoints scoped strictly to **Indian equities** on **NSE** (`.NS`) and **BSE** (`.BO`) in `INR` currency:

- **Symbol Normalization (`backend/data/symbols.py`):** Normalizes symbols with or without `.NS`/`.BO` suffixes, validates explicit exchange selection, and rejects non-Indian suffixes/exchanges (e.g., `.US`, `NASDAQ`, `NYSE`) and malformed tickers.
- **Yahoo Finance Fetching (`backend/data/yahoo_service.py`):** `fetch_historical_data()` fetches daily (`1d`) historical bars over a configurable date range or period with timeout support and explicit error classification (`SymbolNotFoundError`, `NoHistoricalDataError`, `UpstreamDataError`).
- **DataFrame Normalization (`backend/data/validation.py`):** Flattens `yfinance` `MultiIndex` columns, validates OHLCV envelopes (`high >= max(open, close)`, `low <= min(open, close)`, positive prices, non-negative volume), sorts ascending by date, and removes duplicates without fabricating prices.
- **Database Models & Persistence (`database/models.py`, `backend/data/repository.py`):**
  - `stocks`: Stores `symbol`, `exchange` (`NSE`/`BSE`), unique `yahoo_symbol`, `currency` (`INR`), and UTC timestamps with unique `(symbol, exchange)` constraint.
  - `historical_prices`: Stores `stock_id` (FK with `ON DELETE CASCADE`), `date`, `open`/`high`/`low`/`close`/`adj_close` (`Numeric(14, 4)`), and `volume` (`BigInteger`) with unique `(stock_id, date)` constraint and OHLCV check constraints.
  - `backend/data/repository.py` provides `get_stock`, `get_or_create_stock`, `list_stocks`, `upsert_historical_prices`, and ascending `get_historical_prices`.

### Database Migrations

Apply or inspect Alembic schema migrations without affecting existing user accounts:

```powershell
.\.venv\Scripts\python.exe -m alembic current
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic downgrade -1
```

### Market Data API Endpoints (Authenticated)

All `/market/*` endpoints require an authenticated session cookie; `POST` endpoints also require the `X-CSRF-Token` header.

- **`POST /market/stocks/fetch`**: Fetch daily historical data via Yahoo Finance (or serve cached completed date ranges unless `refresh=true`) and upsert into SQLite.
  - Example request:
    ```json
    {
      "symbol": "RELIANCE",
      "exchange": "NSE",
      "start_date": "2025-01-01",
      "end_date": "2025-01-10",
      "refresh": false
    }
    ```
  - Example response (`200 OK`):
    ```json
    {
      "stock": {
        "id": 1,
        "symbol": "RELIANCE",
        "exchange": "NSE",
        "yahoo_symbol": "RELIANCE.NS",
        "currency": "INR",
        "created_at": "2026-12-06T06:50:00Z",
        "updated_at": "2026-12-06T06:50:00Z"
      },
      "fetched_from_yahoo": true,
      "records_inserted": 6,
      "records_updated": 0,
      "total_records": 6,
      "records": [
        {
          "date": "2025-01-02",
          "open": 1220.0,
          "high": 1245.5,
          "low": 1218.0,
          "close": 1240.25,
          "adj_close": 1238.1,
          "volume": 12450320
        }
      ]
    }
    ```
- **`GET /market/stocks`**: List persisted Indian equities (optional `?exchange=NSE` or `?exchange=BSE`) with record counts and date bounds.
- **`GET /market/stocks/{symbol}/prices`**: Retrieve stored daily OHLCV records in ascending date order (optional `?exchange=NSE&start_date=2025-01-01&end_date=2025-01-10`).

---

## Technical Indicators (Phase 3)

The `backend/indicators/` package dynamically computes technical indicators from persisted SQLite closing prices without adding extra database tables/migrations or calling external APIs.

### Supported Indicators & Methodology

All indicators sort input rows chronologically, operate strictly causally (zero look-ahead bias), retain full `float64` precision internally, and return `NaN` (`null` in JSON) during insufficient warm-up periods rather than substituting zeros:

- **SMA 20 (`sma_20`) & SMA 50 (`sma_50`):** Rolling arithmetic mean of daily closing prices; first `19` and `49` rows respectively are `null`.
- **EMA 12 (`ema_12`) & EMA 26 (`ema_26`):** Causal exponential moving average ($\alpha = \frac{2}{N + 1}$), seeded at index $N - 1$ with the initial $N$-day SMA and updated with `ewm(span=N, adjust=False)`; first `11` and `25` rows respectively are `null`.
- **RSI 14 (`rsi_14`):** Standard Wilder smoothing ($\alpha = \frac{1}{14}$), seeded at index `14` with the 14-period arithmetic mean gain and loss (first `14` rows are `null`). Handles boundaries cleanly (`100.0` when average loss is zero and gain > 0, `0.0` when average gain is zero and loss > 0, `50.0` when prices are flat), bounded within `[0, 100]`.
- **MACD (`macd`, `macd_signal`, `macd_histogram`):**
  - `macd` = `EMA(12) - EMA(26)` (available from bar index `25`).
  - `macd_signal` = SMA-seeded `EMA(9)` of the `macd` series (available from bar index `33`).
  - `macd_histogram` = `macd - macd_signal` (available from bar index `33`).

### Technical Indicators API Endpoint

- **`GET /market/stocks/{symbol}/indicators`** (requires authenticated session cookie; never triggers Yahoo Finance fetches; returns `404` if stock or stored prices are missing).
  - Query parameters:
    - `exchange` (optional if `.NS`/`.BO` suffix is included, otherwise `NSE` or `BSE`)
    - `start_date` (optional ISO `YYYY-MM-DD`; warm-up uses earlier stored candles before `start_date`)
    - `end_date` (optional ISO `YYYY-MM-DD`; requires `start_date`; no bars after `end_date` are read)
  - Example response (`200 OK`, rounded to 4 decimals at serialization):
    ```json
    {
      "stock": {
        "id": 1,
        "symbol": "RELIANCE",
        "exchange": "NSE",
        "yahoo_symbol": "RELIANCE.NS",
        "currency": "INR",
        "created_at": "2026-12-06T06:50:00Z",
        "updated_at": "2026-12-06T06:50:00Z"
      },
      "total_records": 60,
      "earliest_date": "2025-01-01",
      "latest_date": "2025-03-25",
      "records": [
        {
          "date": "2025-01-01",
          "open": 2394.75,
          "high": 2403.75,
          "low": 2391.75,
          "close": 2397.75,
          "adj_close": 2397.25,
          "volume": 1000000,
          "sma_20": null,
          "sma_50": null,
          "ema_12": null,
          "ema_26": null,
          "rsi_14": null,
          "macd": null,
          "macd_signal": null,
          "macd_histogram": null
        },
        {
          "date": "2025-03-25",
          "open": 2663.25,
          "high": 2672.25,
          "low": 2660.25,
          "close": 2666.25,
          "adj_close": 2665.75,
          "volume": 1029500,
          "sma_20": 2623.5,
          "sma_50": 2556.0,
          "ema_12": 2641.6152,
          "ema_26": 2610.3137,
          "rsi_14": 68.4211,
          "macd": 31.3015,
          "macd_signal": 30.8924,
          "macd_histogram": 0.4091
        }
      ]
    }
    ```

### Testing Phase 3 Indicators

Run the indicator calculation and endpoint suites offline:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_indicators.py tests\test_indicators_api.py -v
```

Or run the entire test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

---

## ML Data Preparation & Dataset Engineering (Phase 4.1)

The `backend/ml/` package transforms persisted SQLite historical market data into chronological, leakage-safe datasets ready for individual per-stock LSTM models. **Phase 4.1 implements data preparation only** — actual LSTM model training (Phase 4.2) and prediction APIs (Phase 4.3) are not yet implemented.

### Core Strategy & Dynamic Indian Market Scope
- **Dynamic NSE/BSE Universe:** `StockIdentity.from_symbol()` resolves any valid Indian equity dynamically using exchange-specific rules (`NSE` `.NS` vs `BSE` `.BO`) with no hardcoded stock whitelist. Full-market data availability remains subject to what the underlying historical data provider supports for a given security.
- **Individual LSTM Model Identity:** Each stock listing is uniquely identified by `(exchange, canonical_symbol)` (`model_key`, e.g., `NSE__RELIANCE`, `NSE__TCS`, `BSE__RELIANCE`) so NSE and BSE datasets and scalers never collide or mix.

### Features, Lookback Windows & Target
- **13 Input Features (`FEATURE_COLUMNS`):**
  - **Market OHLCV (5):** `open`, `high`, `low`, `close`, `volume`
  - **Phase 3 Technical Indicators (8):** `sma_20`, `sma_50`, `ema_12`, `ema_26`, `rsi_14`, `macd`, `macd_signal`, `macd_histogram`
- **Target Variable:** Next chronological trading day's `close` price.
- **Sequence Lengths:**
  - **Default:** `90` trading days (`DEFAULT_SEQUENCE_LENGTH = 90`, producing shape `(samples, 90, 13)`).
  - **Supported Alternative:** `60` trading days (`ALTERNATIVE_SEQUENCE_LENGTH = 60`, configurable via `MLDatasetConfig(sequence_length=...)` for comparative benchmarking).

### Leakage-Safe Normalization & Chronological Splitting
- **Strict Chronological Split (`70% / 15% / 15%` defaults):** Training targets precede validation targets, and validation targets precede test targets with zero shuffling and zero target overlap. Validation and test sequences retain preceding historical context across partition boundaries.
- **Separate Training-Only Scalers (`StockMinMaxScaler`):** Maintains independent `feature_scaler` and `target_scaler` instances bound to one `StockIdentity`.
  - `feature_scaler` fits **only** feature rows inside `X_train` (`0 .. train_samples + sequence_length - 2`).
  - `target_scaler` fits **only** `y_train` target values (`sequence_length .. train_samples + sequence_length - 1`).
  - Fitted scalers are locked against refitting, never see validation or test target observations, enforce stock identity checks, and support `inverse_transform()` back to original `INR` price scale.
- **Data Eligibility & Warm-Up Rules:** OHLCV rows with invalid dates, duplicate dates, booleans, `NaN`/`Inf`, negative volume, or invalid OHLC envelopes raise `MLDataValidationError` without silent repair or interpolation. Leading Phase 3 warm-up rows (49 bars for `sma_50`) are explicitly trimmed, and stocks without enough valid observations for complete 3-way splits raise `InsufficientHistoricalDataError`.

### Testing Phase 4.1 ML Data Preparation

Run the offline Phase 4.1 ML dataset test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_ml_data_preparation.py -v
```

---

## LSTM Architecture, Training & Evaluation (Phase 4.2)

Phase 4.2 builds per-stock TensorFlow/Keras LSTM forecasting models strictly on top of Phase 4.1's `PreparedStockDataset`, without sharing weights or scalers across stocks and without exposing prediction APIs yet.

- **LSTM Architecture (`backend/ml/model.py`):** Accepts dynamic `(sequence_length, 13)` inputs (supporting both 90-day default and 60-day configurations), stacks configurable `LSTM(64, return_sequences=True)` -> `Dropout(0.2)` -> optional `LSTM(32)` -> `Dropout(0.2)` -> `Dense(1, activation="linear")`, and compiles with Adam + Mean Squared Error loss.
- **Per-Stock Model Isolation (`backend/ml/artifacts.py`):** Every Indian stock model is isolated under `artifacts/models/{exchange}/{canonical_symbol}/` (`model.keras` + atomic `metadata.json`), keyed by `StockIdentity.model_key` (e.g., `NSE__RELIANCE`, `BSE__RELIANCE`, `NSE__TCS`) and gitignored via `artifacts/`. Loaded artifacts verify identity consistency across model metadata and persisted scalers.
- **Training Workflow, Validation & Early Stopping (`backend/ml/trainer.py`):** `train_stock_lstm_model()` sets Python/NumPy/TensorFlow random seeds, trains strictly on `dataset.train` without refitting scalers or reading `dataset.test`, monitors `validation_data` loss with `EarlyStopping(restore_best_weights=True)` and `ModelCheckpoint`, and persists the best validation model alongside training history and metadata.
- **Native Windows CPU Note:** TensorFlow (`2.22.0`) runs natively on Windows CPU (official native Windows GPU support ended after TensorFlow 2.10).
- **Evaluation & Backtesting (`backend/ml/evaluation.py`):** `evaluate_stock_lstm_model()` evaluates only the untouched `dataset.test` split, inverse-transforms scaled predictions and targets back to `INR`, computes `RMSE`, `MAE`, and zero-safe `MAPE`, and compares performance chronologically against a causal persistence baseline (predicting tomorrow's close as the latest close in each test window). Neither evaluation nor backtesting guarantees future price accuracy or profitable trading.

### Testing Phase 4.2 LSTM Training & Evaluation

Run the offline Phase 4.2 LSTM training, artifact, and backtest suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_ml_lstm_training.py -v
```

---

## Prediction API & Dashboard Integration (Phase 4.3)

Phase 4.3 exposes authenticated next-trading-session prediction endpoints (`backend/predictions/`, `backend/ml/predictor.py`) backed strictly by stored SQLite historical records and per-stock trained LSTM artifacts. Prediction requests **never** refit scalers, **never** trigger automatic training/retraining, and **never** make external Yahoo Finance requests.

### Prediction Workflow
1. Resolve `(exchange, canonical_symbol)` dynamically via `StockIdentity`.
2. Verify stock presence in SQLite and load the matching isolated artifact from `artifacts/models/{exchange}/{canonical_symbol}/` (`SHA-256` checksum and scaler identities verified).
3. Enforce data freshness and compute the 13 ordered Phase 3 features (`open`, `high`, `low`, `close`, `volume`, `sma_20`, `sma_50`, `ema_12`, `ema_26`, `rsi_14`, `macd`, `macd_signal`, `macd_histogram`).
4. Scale the final `sequence_length` (90-day default or 60-day) window using the saved feature scaler, run `model.predict()`, and inverse-transform the scalar output back into `INR` via the saved target scaler.

### Model Availability & Data Freshness Policy
- **Availability Statuses (`GET /predictions/availability/{symbol}`):** Distinguishes cleanly among `"stock_not_found"`, `"model_not_trained"`, `"artifact_corrupted"`, `"insufficient_history"`, `"data_stale"`, and `"ready"`. Unavailable models are never presented as forecasts.
- **Freshness Threshold (`PREDICTION_MAX_DATA_AGE_DAYS`, default `5` calendar days):** Measures calendar days elapsed between the latest stored trading bar and current IST date. A 5-day tolerance accommodates weekends (2 days) and extended NSE/BSE exchange holiday weekends (3–4 days) while rejecting genuinely stale data with `409 Conflict`.
- **Next-Session Disclaimer:** Because Indian equity markets close on weekends and exchange holidays, forecasts target the next chronological NSE/BSE trading session rather than assuming calendar tomorrow is a trading day. Outputs are experimental estimates and never guarantee future prices or profitable trading.

### Prediction Endpoints (Authenticated)
- **`GET /predictions/availability/{symbol}`** (requires session cookie; optional `?exchange=NSE` or `?exchange=BSE`): returns `PredictionAvailabilityResponse`.
- **`POST /predictions`** (requires session cookie + `X-CSRF-Token`): returns `PredictionResponse` (`400` invalid symbol/exchange, `404` missing stock or untrained model, `409` stale market data, `422` insufficient/invalid data, `500` corrupt artifact/inference failure without leaking internal paths).
  - Example request:
    ```json
    {
      "symbol": "RELIANCE",
      "exchange": "NSE"
    }
    ```
  - Example response (`200 OK`):
    ```json
    {
      "exchange": "NSE",
      "symbol": "RELIANCE",
      "yahoo_symbol": "RELIANCE.NS",
      "currency": "INR",
      "predicted_close_inr": 2654.125,
      "last_available_close_inr": 2642.5,
      "last_available_date": "2026-12-04",
      "predicted_change_inr": 11.625,
      "predicted_change_percent": 0.4399,
      "model_version": "v1",
      "model_trained_at_utc": "2026-12-06T08:00:00+00:00",
      "lookback_window": 90,
      "generated_at_utc": "2026-12-06T08:25:00+00:00",
      "data_freshness_status": "fresh",
      "data_age_days": 2,
      "max_data_age_days": 5,
      "target_session_note": "Forecast targets the next chronological NSE/BSE trading session closing price after the last available historical bar (weekends and exchange holidays are not trading days).",
      "disclaimer": "Experimental Machine Learning Forecast: Predictions are generated from historical OHLCV and technical indicators for educational/research use only, may be inaccurate, and must not be treated as financial advice or a guarantee of future returns."
    }
    ```

### Streamlit Dashboard Usage
When logged into the Streamlit dashboard (`frontend/pages/dashboard.py`), select **NSE** or **BSE**, enter a canonical stock ticker (e.g., `RELIANCE`, `TCS`, `500325`), and choose **Check Model & Data Availability** or **Generate Next-Close Prediction**. Real-time availability metrics, next-close estimates in `INR`, model metadata, freshness age, and the experimental disclaimer render only from live backend responses (no simulated numbers).

### Testing Phase 4.3 Predictions API

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_predictions_api.py -v
```
