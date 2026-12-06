"""Cryptographically secure token generation and keyed hashing."""

from __future__ import annotations

import hashlib
import hmac
import secrets

from backend.config import get_settings


def generate_secure_token(nbytes: int = 32) -> str:
    """Generate a URL-safe cryptographically random token."""
    return secrets.token_urlsafe(nbytes)


def hash_token(raw_token: str, secret_key: str | None = None) -> str:
    """Compute keyed HMAC-SHA256 hex digest for safe database storage."""
    if not raw_token:
        raise ValueError("Token must not be empty.")
    key = (secret_key if secret_key is not None else get_settings().SECRET_KEY).encode("utf-8")
    return hmac.new(key, raw_token.encode("utf-8"), hashlib.sha256).hexdigest()


def constant_time_equals(val_a: str, val_b: str) -> bool:
    """Compare two strings in constant time."""
    return hmac.compare_digest(val_a.encode("utf-8"), val_b.encode("utf-8"))
