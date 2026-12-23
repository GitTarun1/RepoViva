"""Simple in-memory per-IP sliding-window rate limiter (no Redis needed)."""

from collections import defaultdict, deque
import math
import threading
import time

from fastapi import Request
from fastapi.responses import JSONResponse


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window request limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str, now_ts: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = now_ts if now_ts is not None else time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self.window_seconds) - now))
                return False, retry_after

            bucket.append(now)
            return True, 0


def client_ip_from_request(request: Request) -> str:
    """Return the direct client host (never blindly trusting spoofable X-Forwarded-For)."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit_exceeded_response(retry_after_seconds: int) -> JSONResponse:
    """Standard HTTP 429 response with Retry-After header."""
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded. Retry after {retry_after_seconds} seconds."},
        headers={"Retry-After": str(retry_after_seconds)},
    )
