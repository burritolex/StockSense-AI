"""Thread-safe in-memory sliding-window rate limiter with automatic bucket cleanup."""

from __future__ import annotations

import math
import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Tracks attempt timestamps per key over a sliding window and evicts expired buckets."""

    _CLEANUP_INTERVAL = 128

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = {}
        self._expiries: dict[str, float] = {}
        self._op_count = 0
        self._lock = threading.Lock()

    def _prune_key(self, key: str, cutoff: float) -> deque[float] | None:
        bucket = self._events.get(key)
        if bucket is None:
            return None
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            self._events.pop(key, None)
            self._expiries.pop(key, None)
            return None
        return bucket

    def _maybe_sweep_expired(self, now: float) -> None:
        self._op_count += 1
        if self._op_count < self._CLEANUP_INTERVAL:
            return
        self._op_count = 0
        expired_keys = [k for k, exp in self._expiries.items() if exp <= now]
        for key in expired_keys:
            self._events.pop(key, None)
            self._expiries.pop(key, None)

    def is_limited(self, key: str, max_attempts: int, window_seconds: int) -> tuple[bool, int]:
        """Check whether key has reached max_attempts without allocating or recording."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            self._maybe_sweep_expired(now)
            bucket = self._prune_key(key, cutoff)
            if bucket is not None and len(bucket) >= max_attempts:
                retry_after = max(1, math.ceil(bucket[0] + window_seconds - now))
                return True, retry_after
            return False, 0

    def record(self, key: str, window_seconds: int) -> None:
        """Record an event timestamp for key."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            self._maybe_sweep_expired(now)
            bucket = self._prune_key(key, cutoff)
            if bucket is None:
                bucket = deque()
                self._events[key] = bucket
            bucket.append(now)
            self._expiries[key] = max(self._expiries.get(key, 0.0), now + window_seconds)

    def check_and_record(
        self, key: str, max_attempts: int, window_seconds: int
    ) -> tuple[bool, int]:
        """Atomically check limit and record attempt if allowed. Returns (allowed, retry_after)."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            self._maybe_sweep_expired(now)
            bucket = self._prune_key(key, cutoff)
            if bucket is not None and len(bucket) >= max_attempts:
                retry_after = max(1, math.ceil(bucket[0] + window_seconds - now))
                return False, retry_after
            if bucket is None:
                bucket = deque()
                self._events[key] = bucket
            bucket.append(now)
            self._expiries[key] = max(self._expiries.get(key, 0.0), now + window_seconds)
            return True, 0

    def reset(self, key: str) -> None:
        """Clear recorded attempts for a key (e.g. after successful login)."""
        with self._lock:
            self._events.pop(key, None)
            self._expiries.pop(key, None)

    def sweep_expired(self) -> int:
        """Manually evict all expired buckets and return count removed."""
        now = time.monotonic()
        with self._lock:
            expired_keys = [k for k, exp in self._expiries.items() if exp <= now]
            for key in expired_keys:
                self._events.pop(key, None)
                self._expiries.pop(key, None)
            return len(expired_keys)

    def active_bucket_count(self) -> int:
        """Return number of currently tracked non-empty rate-limit buckets."""
        with self._lock:
            return len(self._events)

    def clear_all(self) -> None:
        """Reset all rate limiter state (intended for automated tests)."""
        with self._lock:
            self._events.clear()
            self._expiries.clear()
            self._op_count = 0


rate_limiter = SlidingWindowRateLimiter()
