"""Application configuration loaded from environment variables."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_DEV_FALLBACK_SECRET = "dev-only-insecure-secret-key-change-before-production"


class Settings(BaseSettings):
    """Typed configuration for StockSense AI backend and database."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_ENV: Literal["development", "testing", "production"] = "development"
    SECRET_KEY: str = ""
    DATABASE_URL: str = "sqlite:///./stocksense.db"

    SMTP_HOST: str = ""
    SMTP_PORT: int = Field(default=587, ge=1, le=65535)
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM_EMAIL: str = ""
    SMTP_USE_TLS: bool = True
    SMTP_USE_SSL: bool = False

    FRONTEND_URL: str = "http://localhost:8501"
    BACKEND_URL: str = "http://localhost:8000"

    DEV_LOG_EMAIL_LINKS: bool = False

    # Session and token lifetimes
    SESSION_COOKIE_NAME: str = "stocksense_session"
    CSRF_COOKIE_NAME: str = "stocksense_csrf"
    SESSION_EXPIRE_HOURS: int = Field(default=24, ge=1)
    EMAIL_VERIFICATION_EXPIRE_MINUTES: int = Field(default=60, ge=1)
    PASSWORD_RESET_EXPIRE_MINUTES: int = Field(default=30, ge=1)

    # Rate limits
    LOGIN_RATE_LIMIT_MAX_ATTEMPTS: int = Field(default=5, ge=1)
    LOGIN_RATE_LIMIT_WINDOW_SECONDS: int = Field(default=900, ge=1)
    EMAIL_RATE_LIMIT_MAX_ATTEMPTS: int = Field(default=3, ge=1)
    EMAIL_RATE_LIMIT_WINDOW_SECONDS: int = Field(default=900, ge=1)

    # Machine learning artifact and prediction freshness settings (Phase 4.3)
    MODEL_ARTIFACT_ROOT: str = "artifacts/models"
    PREDICTION_MAX_DATA_AGE_DAYS: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_security_settings(self) -> "Settings":
        if self.SMTP_USE_SSL:
            if "SMTP_USE_TLS" in self.model_fields_set and self.SMTP_USE_TLS:
                raise ValueError("SMTP_USE_TLS and SMTP_USE_SSL cannot both be True.")
            self.SMTP_USE_TLS = False

        if self.APP_ENV == "production":
            if not self.SECRET_KEY or len(self.SECRET_KEY.strip()) < 32:
                raise ValueError(
                    "SECRET_KEY must be set and at least 32 characters in production."
                )
            if self.SECRET_KEY == _DEV_FALLBACK_SECRET:
                raise ValueError("Default development SECRET_KEY is not allowed in production.")
            if self.DEV_LOG_EMAIL_LINKS:
                self.DEV_LOG_EMAIL_LINKS = False
        elif not self.SECRET_KEY.strip():
            logger.warning(
                "SECRET_KEY is not configured; using development fallback key. "
                "Set a strong SECRET_KEY in .env."
            )
            self.SECRET_KEY = _DEV_FALLBACK_SECRET
        return self

    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def is_smtp_configured(self) -> bool:
        return bool(
            self.SMTP_HOST.strip()
            and self.SMTP_FROM_EMAIL.strip()
            and self.SMTP_PORT
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
