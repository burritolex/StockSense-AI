"""FastAPI application entrypoint for StockSense AI Phase 1."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from backend.auth.routes import router as auth_router
from backend.config import get_settings
from backend.market.routes import router as market_router
from backend.predictions.routes import router as predictions_router
from database.database import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("stocksense.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize configuration and run non-destructive database migrations on startup."""
    settings = get_settings()
    if settings.APP_ENV != "testing":
        init_db(use_migrations=True)
    logger.info("StockSense AI API initialized (env=%s).", settings.APP_ENV)
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title="StockSense AI API",
        description="Phase 1 Foundation & Authentication Backend for StockSense AI",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.FRONTEND_URL],
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-CSRF-Token"],
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/auth"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/health", tags=["System"])
    def health_check() -> dict[str, str]:
        """Health check endpoint verifying service availability."""
        return {"status": "ok", "service": "StockSense AI", "phase": "1"}

    application.include_router(auth_router)
    application.include_router(market_router)
    application.include_router(predictions_router)
    return application


app = create_app()
