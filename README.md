# StockSense AI

**Phase 1 & Phase 2 — Foundation, Authentication & Indian Market Data Integration**

StockSense AI is an intelligent stock price forecasting platform being developed across structured engineering phases. Phase 1 establishes the application foundation, modular backend/frontend separation, SQLite/SQLAlchemy persistence with Alembic migrations, and a security-first authentication system. Phase 2 adds Indian equity (NSE/BSE) historical data collection, SQLite market data persistence, and FastAPI `/market/*` endpoints.

> **Scope Note:** Technical indicators (Moving Averages, RSI), sequence generation, LSTM/GRU training, RMSE evaluation, and backtesting are reserved for Phase 3+. Phase 2 supports **Indian equities only** (NSE `.NS` and BSE `.BO`, `INR` currency).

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
│   └── market/
│       ├── __init__.py
│       ├── routes.py           # Protected /market/* endpoints
│       ├── schemas.py          # Market request & response schemas
│       └── service.py          # Cache-aware fetch/store and retrieval orchestration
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
│       ├── dashboard.py        # Phase 1 placeholder (no simulated market stats)
│       └── profile.py          # Minimal identity view, password change, account deletion
├── ml/
│   └── README.md               # Future Phase 2+ ML architecture roadmap
├── tests/
│   ├── conftest.py             # Isolated test SQLite DB & mocked SMTP fixtures
│   ├── test_auth.py            # End-to-end auth, session, CSRF, rate-limit, reset tests
│   ├── test_database.py        # Migration schema, unique constraints & cascade deletion tests
│   ├── test_market_data.py     # Offline Phase 2.1 symbol, OHLC validation & yfinance tests
│   ├── test_market_repository.py # Phase 2.2 SQLite persistence, upsert & migration 0002 tests
│   └── test_market_api.py      # Phase 2.2 FastAPI /market/* endpoint & integration tests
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
